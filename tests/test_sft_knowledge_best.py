"""best checkpoint：baseline 不复制、严格改善才覆盖、完整训练不早停。"""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from train.sft.knowledge_periodic import (
    PeriodicEvaluator,
    entity_strict_metric,
    make_periodic_callback,
)
from train.sft.knowledge_train import parse_args


def spec_file(tmp_path):
    path = tmp_path / "spec.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sets": {
                    "exam": [
                        {
                            "id": "exam/a",
                            "messages": [{"role": "user", "content": "a"}],
                            "max_new_tokens": 2,
                        }
                    ],
                    "training_qa": [
                        {
                            "id": "qa/a",
                            "messages": [{"role": "user", "content": "b"}],
                            "max_new_tokens": 2,
                        }
                    ],
                },
                "score_command": ["unused-grader", "{input}", "{output}"],
            }
        )
    )
    return path


def event_for(correct, *, epoch=0.0, step=0, phase="baseline") -> dict[str, Any]:
    return {
        "epoch": epoch,
        "global_step": step,
        "phase": phase,
        "scoring": {
            "summary_path": f"/score/step-{step}.json",
            "scores": {
                "snapshots": [
                    {
                        "epoch": epoch,
                        "global_step": step,
                        "phase": phase,
                        "sets": {
                            "exam": {
                                "entity": {
                                    "complete": True,
                                    "strict": {
                                        "accuracy": correct / 99,
                                        "correct": correct,
                                        "accuracy_denominator": 99,
                                    },
                                }
                            },
                            "training_qa": {"strict": {"accuracy": 1.0}},
                        },
                    }
                ]
            },
        },
    }


class FakeSaver:
    def __init__(self, filename):
        self.filename = filename
        self.calls = []

    def save_pretrained(self, path, **kwargs):
        self.calls.append(str(path))
        output = Path(path)
        output.mkdir(parents=True, exist_ok=True)
        (output / self.filename).write_text(str(len(self.calls)))


def evaluator_for(tmp_path, **kwargs):
    return PeriodicEvaluator(
        spec_file(tmp_path),
        tmp_path / "periodic-eval",
        save_best_checkpoint=True,
        base_model_path=tmp_path / "base-model",
        **kwargs,
    )


def test_cli_best_is_opt_in():
    base = [
        "--data-dir",
        "data/knowledge/v0/preview",
        "--dataset-config",
        "qa_only",
        "--output",
        "outputs/test-unused",
    ]
    assert parse_args(base).save_best_checkpoint is False
    args = parse_args(base + ["--save-best-checkpoint", "--skip-final-save"])
    assert args.save_best_checkpoint and args.skip_final_save


def test_no_improvement_points_to_base_without_copy(tmp_path):
    evaluator = evaluator_for(tmp_path)
    model, tokenizer = FakeSaver("model.json"), FakeSaver("tokenizer.json")
    evaluator.consider_best(model, tokenizer, event_for(38))
    evaluator.consider_best(
        model, tokenizer, event_for(38, epoch=5.0, step=125, phase="periodic")
    )
    evaluator.consider_best(
        model, tokenizer, event_for(0, epoch=30.0, step=750, phase="final")
    )
    metadata = json.loads((tmp_path / "best-checkpoint.json").read_text())
    assert metadata["kind"] == "baseline"
    assert metadata["checkpoint"] == str(tmp_path / "base-model")
    assert metadata["epoch"] == metadata["global_step"] == 0
    assert metadata["score"] == 38 / 99
    assert metadata["correct"] == 38 and metadata["denominator"] == 99
    assert not model.calls and not tokenizer.calls
    assert not (tmp_path / "best").exists()
    assert evaluator.report()["best"] == metadata


def test_strict_improvements_overwrite_only_one_best_directory(tmp_path):
    evaluator = evaluator_for(tmp_path)
    model, tokenizer = FakeSaver("model.json"), FakeSaver("tokenizer.json")
    for event in (
        event_for(38),
        event_for(56, epoch=5.0, step=125, phase="periodic"),
        event_for(56, epoch=10.0, step=250, phase="periodic"),
        event_for(50, epoch=15.0, step=375, phase="periodic"),
        event_for(60, epoch=20.0, step=500, phase="periodic"),
        event_for(0, epoch=30.0, step=750, phase="final"),
    ):
        evaluator.consider_best(model, tokenizer, event)
    path = tmp_path / "best"
    assert model.calls == tokenizer.calls == [str(path), str(path)]
    assert (path / "model.json").read_text() == "2"
    assert [p.name for p in tmp_path.iterdir() if p.is_dir()] == ["best"]
    metadata = json.loads((tmp_path / "best-checkpoint.json").read_text())
    assert metadata["kind"] == "trained"
    assert metadata["score"] == 60 / 99 and metadata["baseline_score"] == 38 / 99
    assert metadata["epoch"] == 20 and metadata["global_step"] == 500
    assert metadata["checkpoint"] == str(path)
    assert metadata["metric"] == "exam.entity.strict.accuracy"


def test_disabled_best_does_not_read_score_or_save(tmp_path):
    evaluator = PeriodicEvaluator(spec_file(tmp_path), tmp_path / "periodic-eval")
    model, tokenizer = FakeSaver("model.json"), FakeSaver("tokenizer.json")
    evaluator.consider_best(model, tokenizer, {})
    assert not model.calls and evaluator.best_checkpoint is None
    assert not (tmp_path / "best-checkpoint.json").exists()


@pytest.mark.parametrize("missing", ["baseline", "base", "command", "exam"])
def test_best_requires_baseline_and_scoring(tmp_path, missing):
    path = spec_file(tmp_path)
    spec = json.loads(path.read_text())
    if missing == "command":
        spec.pop("score_command")
    if missing == "exam":
        spec["sets"]["exam"] = []
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="save-best-checkpoint"):
        PeriodicEvaluator(
            path,
            tmp_path / "periodic-eval",
            save_best_checkpoint=True,
            baseline=missing != "baseline",
            base_model_path=None if missing == "base" else tmp_path / "base-model",
        )


def test_missing_baseline_and_incomplete_metric_fail(tmp_path):
    evaluator = evaluator_for(tmp_path)
    model, tokenizer = FakeSaver("model.json"), FakeSaver("tokenizer.json")
    with pytest.raises(ValueError, match="baseline"):
        evaluator.consider_best(
            model, tokenizer, event_for(56, epoch=5, step=125, phase="periodic")
        )
    event = event_for(38)
    event["scoring"]["scores"]["snapshots"][0]["sets"]["exam"]["entity"]["complete"] = (
        False
    )
    with pytest.raises(ValueError, match="不完整"):
        evaluator.consider_best(model, tokenizer, event)
    assert not model.calls and evaluator.best_checkpoint is None


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -0.1, 1.1, True])
def test_nonfinite_or_invalid_accuracy_is_rejected(value):
    event = event_for(38)
    scores = event["scoring"]["scores"]
    scores["snapshots"][0]["sets"]["exam"]["entity"]["strict"]["accuracy"] = value
    with pytest.raises(ValueError, match="accuracy"):
        entity_strict_metric(scores, event)


def test_metric_selects_matching_snapshot_and_rejects_ambiguity():
    event = event_for(56, epoch=5, step=125, phase="periodic")
    scores = event["scoring"]["scores"]
    scores["snapshots"].insert(0, event_for(38)["scoring"]["scores"]["snapshots"][0])
    assert entity_strict_metric(scores, event)["score"] == 56 / 99
    scores["snapshots"].append(scores["snapshots"][-1])
    with pytest.raises(ValueError, match="唯一"):
        entity_strict_metric(scores, event)


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_cpu_real_training_saves_best_but_continues_to_bad_final(
    tmp_path, mode, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pytest.importorskip("trl")
    path = Path(__file__).with_name("test_sft_knowledge_train.py")
    definition = importlib.util.spec_from_file_location("best_train_fixture", path)
    assert definition is not None and definition.loader is not None
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    trainer, masks, update = module.build_cpu_trainer(tmp_path / "trainer", mode)
    tokenizer = trainer.processing_class
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}{% if add_generation_prompt %}a{% endif %}"
    grader = tmp_path / "grader.py"
    grader.write_text(
        "import json,os,sys\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES']==''\n"
        "r=json.loads(open(sys.argv[1]).readline())\n"
        "n={0:38,1:56,2:0}[r['global_step']]\n"
        "s={'epoch':r['epoch'],'global_step':r['global_step'],'sets':{'exam':{'entity':{'complete':True,'strict':{'correct':n,'accuracy_denominator':99,'accuracy':n/99}}}}}\n"
        "json.dump({'snapshots':[s]},open(sys.argv[2],'w'))\n"
    )
    path = spec_file(tmp_path)
    spec: dict[str, Any] = json.loads(path.read_text())
    spec["score_command"] = [sys.executable, str(grader), "{input}", "{output}"]
    path.write_text(json.dumps(spec))
    evaluator = PeriodicEvaluator(
        path,
        tmp_path / "periodic-eval",
        every_steps=1,
        batch_size=4,
        save_best_checkpoint=True,
        base_model_path=tmp_path / "base-model",
    )
    trainer.add_callback(make_periodic_callback(evaluator, trainer, tokenizer))
    trainer.train()
    assert trainer.state.global_step == 2  # best 在 step1，仍完整跑到 final step2。
    assert update.result is not None and update.result["passed"]
    assert masks.report()["rows_checked"] == 8
    assert evaluator.best_checkpoint is not None
    assert evaluator.best_checkpoint["global_step"] == 1
    assert evaluator.best_checkpoint["score"] == 56 / 99
    assert evaluator.events[-1]["global_step"] == 2
    assert evaluator.events[-1]["best_checkpoint"] == evaluator.best_checkpoint
    expected = "adapter_config.json" if mode == "lora" else "config.json"
    assert (tmp_path / "best" / expected).exists()
    assert (tmp_path / "best" / "tokenizer.json").exists()
    assert len(list((tmp_path / "best").glob("*.safetensors"))) == 1
    assert not (tmp_path / "final").exists()
    assert trainer.model.training
