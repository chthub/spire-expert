"""周期在内存生成：纯文本接口、恢复状态、回调调度和无 GPU 子进程评分。"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from train.sft.knowledge_periodic import (
    PeriodicEvaluator,
    load_eval_spec,
    make_periodic_callback,
)
from train.sft.knowledge_train import parse_args


def write_spec(path, *, score=False):
    spec: dict[str, Any] = {
        "schema_version": 1,
        "sets": {
            "exam": [
                {
                    "id": "exam/a",
                    "messages": [{"role": "user", "content": "a"}],
                    "max_new_tokens": 2,
                },
                {
                    "id": "exam/b",
                    "messages": [{"role": "user", "content": "a b"}],
                    "max_new_tokens": 2,
                },
            ],
            "training_qa": [
                {
                    "id": "qa/a",
                    "messages": [{"role": "user", "content": "b"}],
                    "max_new_tokens": 2,
                }
            ],
        },
    }
    if score:
        script = path.parent / "score_fixture.py"
        script.write_text(
            "import json, os, sys\n"
            "assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
            "rows=[json.loads(line) for line in open(sys.argv[1])]\n"
            "assert all({'set_name','id','content','finish_reason','epoch','global_step'} <= row.keys() for row in rows)\n"
            "json.dump({'rows':len(rows),'sets':sorted({r['set_name'] for r in rows})},open(sys.argv[2],'w'))\n"
        )
        spec["score_command"] = [sys.executable, str(script), "{input}", "{output}"]
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


@pytest.fixture
def cpu_trainer(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pytest.importorskip("trl")
    # 复用既有纯 CPU 小模型 fixture；不修改既有训练／评测代码。
    path = Path(__file__).with_name("test_sft_knowledge_train.py")
    spec = importlib.util.spec_from_file_location("knowledge_train_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trainer, masks, update = module.build_cpu_trainer(tmp_path / "trainer", "full")
    from tokenizers.pre_tokenizers import Whitespace

    tokenizer = trainer.processing_class
    tokenizer.backend_tokenizer.pre_tokenizer = Whitespace()
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}{% if add_generation_prompt %}a{% endif %}"
    return trainer, tokenizer, masks, update


def test_periodic_cli_and_defaults():
    args = parse_args(
        [
            "--data-dir",
            "outputs/sft/knowledge-retention/input",
            "--dataset-config",
            "qa_only",
            "--output",
            "outputs/test-unused",
            "--periodic-eval-spec",
            "outputs/spec.json",
            "--eval-every-epochs",
            "5",
            "--eval-every-steps",
            "10",
            "--eval-batch-size",
            "4",
            "--skip-final-save",
        ]
    )
    assert args.eval_max_new_tokens == 1024
    assert args.eval_batch_size == 4 and args.eval_every_epochs == 5
    assert args.eval_every_steps == 10 and args.skip_final_save


def test_spec_accepts_fixed_exam_and_training_qa_budgets(tmp_path):
    path = write_spec(tmp_path / "spec.json")
    spec = json.loads(path.read_text())
    spec["sets"]["exam"][0]["max_new_tokens"] = 1024
    spec["sets"]["training_qa"][0]["max_new_tokens"] = 512
    path.write_text(json.dumps(spec))
    assert load_eval_spec(path) == spec
    evaluator = PeriodicEvaluator(path, tmp_path / "periodic", batch_size=4)
    assert evaluator.every_epochs == 5


@pytest.mark.parametrize(
    "change", ["version", "duplicate", "exam_budget", "qa_budget", "messages", "score"]
)
def test_bad_spec_refused_before_training(tmp_path, change):
    path = write_spec(tmp_path / "spec.json")
    spec = json.loads(path.read_text())
    if change == "version":
        spec["schema_version"] = 2
    elif change == "duplicate":
        spec["sets"]["exam"].append(spec["sets"]["exam"][0])
    elif change == "exam_budget":
        spec["sets"]["exam"][0]["max_new_tokens"] = 1025
    elif change == "qa_budget":
        spec["sets"]["training_qa"][0]["max_new_tokens"] = 513
    elif change == "messages":
        spec["sets"]["exam"][0]["messages"] = []
    else:
        spec["score_command"] = ["missing-placeholders"]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        load_eval_spec(path)


def test_greedy_generation_usage_scoring_and_model_state_restore(tmp_path, cpu_trainer):
    trainer, tokenizer, _, _ = cpu_trainer
    evaluator = PeriodicEvaluator(
        write_spec(tmp_path / "spec.json", score=True),
        tmp_path / "periodic",
        batch_size=4,
    )
    model = trainer.model
    model.train()
    model.config.use_cache = False
    calls = []
    generate = model.generate

    def recording_generate(**kwargs):
        assert model.training is False and model.config.use_cache is True
        assert tokenizer.padding_side == "left"
        assert kwargs["do_sample"] is False and kwargs["use_model_defaults"] is False
        assert kwargs["output_scores"] is False and kwargs["output_logits"] is False
        if kwargs["input_ids"].shape[0] > 1:
            assert kwargs["input_ids"][0, 0] == tokenizer.pad_token_id
        calls.append(kwargs["input_ids"].shape[0])
        return generate(**kwargs)

    model.generate = recording_generate
    event = evaluator.evaluate(
        model, tokenizer, global_step=0, epoch=0.0, phase="baseline"
    )
    assert model.training and model.config.use_cache is False
    assert tokenizer.padding_side == "right"
    assert calls == [2]
    assert event["set_rows"] == {"exam": 2}
    assert event["scoring"]["scores"]["rows"] == 2
    rows = [
        json.loads(line)
        for line in Path(event["predictions_path"]).read_text().splitlines()
    ]
    for row in rows:
        assert row["usage"]["prompt_tokens"] == len(row["input_token_ids"])
        assert row["usage"]["completion_tokens"] == len(row["generated_token_ids"])
        assert row["finish_reason"] in {"stop", "length"}
        assert row["messages"] and row["global_step"] == 0
        assert row["generation_batch_size"] == 2
        assert row["padded_input_tokens"] >= len(row["input_token_ids"])
    final = evaluator.evaluate(
        model, tokenizer, global_step=0, epoch=0.0, phase="final"
    )
    assert calls == [2, 1]  # 同 step exam 复用，训练原题仅 final 生成。
    assert final["set_rows"] == {"exam": 2, "training_qa": 1}
    assert final["scoring"]["scores"]["rows"] == 3
    assert len((evaluator.output / "curve.jsonl").read_text().splitlines()) == 2
    assert not list(evaluator.output.rglob("*.safetensors"))


def test_eos_usage_and_default_1024_512_budgets(tmp_path, cpu_trainer):
    import torch

    trainer, tokenizer, _, _ = cpu_trainer
    path = write_spec(tmp_path / "spec.json")
    spec = json.loads(path.read_text())
    for rows in spec["sets"].values():
        for row in rows:
            row.pop("max_new_tokens")
    path.write_text(json.dumps(spec))
    evaluator = PeriodicEvaluator(path, tmp_path / "periodic", batch_size=4)
    limits = []

    def eos_generate(**kwargs):
        assert torch.is_inference_mode_enabled()
        limits.append(kwargs["max_new_tokens"])
        ids = kwargs["input_ids"]
        suffix = torch.tensor(
            [[tokenizer.eos_token_id, tokenizer.pad_token_id]] * len(ids)
        )
        return torch.cat([ids, suffix], dim=1)

    trainer.model.generate = eos_generate
    event = evaluator.evaluate(
        trainer.model, tokenizer, global_step=30, epoch=30.0, phase="final"
    )
    assert limits == [1024, 512]
    rows = [
        json.loads(line)
        for line in Path(event["predictions_path"]).read_text().splitlines()
    ]
    assert all(row["finish_reason"] == "stop" for row in rows)
    assert all(row["usage"]["completion_tokens"] == 1 for row in rows)
    assert all(len(row["raw_generated_token_ids"]) == 2 for row in rows)


def test_generation_failure_still_restores_training_state(tmp_path, cpu_trainer):
    trainer, tokenizer, _, _ = cpu_trainer
    evaluator = PeriodicEvaluator(
        write_spec(tmp_path / "spec.json"), tmp_path / "periodic"
    )
    model = trainer.model
    model.train()
    model.config.use_cache = False

    def fail_generate(**kwargs):
        raise RuntimeError("synthetic generation failure")

    model.generate = fail_generate
    with pytest.raises(RuntimeError, match="synthetic"):
        evaluator.evaluate(model, tokenizer, global_step=0, epoch=0.0, phase="baseline")
    assert model.training and not model.config.use_cache
    assert tokenizer.padding_side == "right"


def test_actual_trainer_step_callbacks_keep_mask_and_update_checks(
    tmp_path, cpu_trainer
):
    trainer, tokenizer, masks, update = cpu_trainer
    evaluator = PeriodicEvaluator(
        write_spec(tmp_path / "spec.json", score=True),
        tmp_path / "periodic",
        every_steps=1,
        batch_size=4,
    )
    trainer.add_callback(make_periodic_callback(evaluator, trainer, tokenizer))
    trainer.train()
    assert update.result is not None and update.result["passed"]
    assert masks.report()["rows_checked"] == 8
    assert [(event["phase"], event["global_step"]) for event in evaluator.events] == [
        ("baseline", 0),
        ("periodic", 1),
        ("final", 2),
    ]
    assert evaluator.total_seconds > 0
    assert all(
        "training_qa" not in event["set_rows"] for event in evaluator.events[:-1]
    )
    assert evaluator.events[-1]["set_rows"]["training_qa"] == 1
    assert trainer.model.training and tokenizer.padding_side == "right"


def test_epoch_0_5_through_30_schedule_without_checkpoints(
    tmp_path, cpu_trainer, monkeypatch
):
    trainer, tokenizer, _, _ = cpu_trainer
    evaluator = PeriodicEvaluator(
        write_spec(tmp_path / "spec.json"),
        tmp_path / "periodic",
        every_epochs=5,
        every_steps=10,
    )
    calls = []

    def record(model, tokenizer, *, global_step, epoch, phase):
        calls.append((global_step, epoch, phase))
        evaluator.last_step = global_step

    monkeypatch.setattr(evaluator, "evaluate", record)
    callback = make_periodic_callback(evaluator, trainer, tokenizer)
    control = SimpleNamespace(should_training_stop=False)
    state = SimpleNamespace(global_step=0, epoch=0, max_steps=60)
    callback.on_train_begin(None, state, control)
    for epoch in range(1, 31):
        state.epoch, state.global_step = epoch, epoch * 2
        callback.on_step_end(None, state, control)
        callback.on_epoch_end(None, state, control)
    callback.on_train_end(None, state, control)
    assert [epoch for _, epoch, _ in calls] == [0, 5, 10, 15, 20, 25, 30]
    assert calls[-1][-1] == "final"
