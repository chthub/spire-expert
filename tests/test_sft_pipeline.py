"""四组编排测试：GPU 检查使用替身，子进程只运行标准库 CPU 代码。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import knowledge_exam as exam
from train.sft.knowledge import pipeline, predict


def training_report():
    return {
        "status": "completed",
        "optimizer_steps": 2,
        "epochs_completed": 0.04,
        "runtime_seconds": {"training": 12.345, "total": 20.0},
        "throughput": {
            "input_tokens_per_second": 1000.125,
            "supervised_tokens_per_second": 500.25,
        },
        "peak_gpu_memory_bytes": 2 * 1024**3,
        "ranks": [
            {
                "peak_gpu_memory_allocated_bytes": 1024**3,
                "peak_gpu_memory_reserved_bytes": 3 * 1024**3,
            },
            {
                "peak_gpu_memory_allocated_bytes": 2 * 1024**3,
                "peak_gpu_memory_reserved_bytes": 5 * 1024**3,
            },
        ],
    }


@pytest.mark.parametrize("training", [None, {}])
def test_markdown_report_without_training_remains_compatible(training):
    report = {"plan": {}, "groups": {}}
    assert "## 训练汇总" not in pipeline.markdown_report(report)
    assert "## 训练汇总" not in pipeline.markdown_report(
        {**report, "training": training}
    )


def test_markdown_training_table_uses_actual_epochs_training_seconds_and_rank_maxima():
    report = {"plan": {}, "groups": {}, "training": {"qa_only": training_report()}}
    markdown = pipeline.markdown_report(report)
    assert "## 训练汇总" in markdown
    assert (
        "| qa_only | 2 | 0.040 | 12.345 | 1000.125 | 500.250 | 2.000 | 5.000 |"
        in markdown
    )


def test_markdown_training_table_handles_missing_metrics_and_zero_steps():
    report = {
        "plan": {},
        "groups": {},
        "training": {
            "qa_only": {
                "optimizer_steps": 0,
                "epochs_completed": 0,
                "peak_gpu_memory_bytes": 1024**3,
            }
        },
    }
    assert (
        "| qa_only | 0 | 0.000 | 缺失 | 缺失 | 缺失 | 1.000 | 缺失 |"
        in pipeline.markdown_report(report)
    )


def question():
    return {
        "id": "q",
        "category": "cards",
        "question_type": "numeric",
        "character": None,
        "question": "测试？",
        "answer": 6,
        "entity_id": "STRIKE",
    }


@pytest.mark.parametrize(
    "gpus", ["", "0,", "0,1,3", "0,1,2,3", "0,0,2", "0,x,2", "3,4,5", "-1", "1,1"]
)
def test_gpu_assignment_rejects_implicit_or_other_users_cards(gpus):
    with pytest.raises(ValueError):
        pipeline.parse_gpus(gpus)


@pytest.mark.parametrize(
    "value,expected", [("0", [0]), ("2", [2]), ("0,2", [0, 2]), ("2,0,1", [2, 0, 1])]
)
def test_gpu_assignment_accepts_nonempty_unique_subsets(value, expected):
    assert pipeline.parse_gpus(value) == expected


def test_unassigned_busy_gpus_do_not_block_gpu_zero(monkeypatch):
    def run(command, **kwargs):
        return SimpleNamespace(
            stdout="0, UUID0, 0, 0\n1, UUID1, 700, 10\n2, UUID2, 700, 20\n"
            if "--query-gpu=index,uuid,memory.used,utilization.gpu" in command
            else "UUID1, 123\nUUID2, 456\n"
        )

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    assert [row["index"] for row in pipeline.check_idle_gpus([0])] == [0]


def test_idle_gpu_inspection_without_cuda(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["check"] and kwargs["capture_output"]
        output = (
            "0, UUID0, 0, 0\n1, UUID1, 4, 0\n2, UUID2, 0, 0\n3, UUID3, 70000, 100\n"
            if "--query-gpu=index,uuid,memory.used,utilization.gpu" in command
            else "UUID3, 123\n"
        )
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    status = pipeline.check_idle_gpus([2, 0, 1])
    assert [item["index"] for item in status] == [2, 0, 1]
    assert len(calls) == 2 and all(command[0] == "nvidia-smi" for command in calls)


@pytest.mark.parametrize(
    "memory,utilization,pids", [(100, 0, ""), (0, 1, ""), (0, 0, "UUID1, 77\n")]
)
def test_gpu_occupied_by_memory_utilization_or_process(
    monkeypatch, memory, utilization, pids
):
    def run(command, **kwargs):
        return SimpleNamespace(
            stdout=f"0, UUID0, 0, 0\n1, UUID1, {memory}, {utilization}\n2, UUID2, 0, 0\n"
            if "--query-gpu=index,uuid,memory.used,utilization.gpu" in command
            else pids
        )

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    with pytest.raises(ValueError, match="未空闲"):
        pipeline.check_idle_gpus([0, 1, 2])


def test_handoff_waits_for_historical_utilization_to_clear(monkeypatch):
    now, waits, queries = [0.0], [], []

    def run(command, **kwargs):
        if "--query-gpu=index,uuid,memory.used,utilization.gpu" in command:
            utilization = 77 if not queries else 0
            queries.append(utilization)
            return SimpleNamespace(stdout=f"0, UUID0, 0, {utilization}\n")
        return SimpleNamespace(stdout="")

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(pipeline.time, "sleep", sleep)
    status = pipeline.wait_for_idle_gpus([0])
    assert queries == [77, 0]
    assert waits == [0.5]
    assert status[0]["utilization_percent"] == 0
    assert status[0]["memory_used_mib"] == 0
    assert status[0]["has_compute_process"] is False


@pytest.mark.parametrize("reason", ["显存仍占用", "仍有计算进程", "利用率仍非零"])
def test_handoff_wait_is_bounded_and_keeps_busy_checks(monkeypatch, reason):
    now, waits, calls = [0.0], [], []

    def busy(gpus):
        calls.append(gpus)
        raise ValueError(reason)

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(pipeline, "check_idle_gpus", busy)
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(pipeline.time, "sleep", sleep)
    with pytest.raises(ValueError, match=f"等待 1 秒后仍未空闲：{reason}"):
        pipeline.wait_for_idle_gpus([0], timeout=1)
    assert waits == [0.5, 0.5]
    assert calls == [[0], [0], [0]]
    assert now[0] == 1.0


def arguments(tmp_path, baseline="offline"):
    return argparse.Namespace(
        python=Path(sys.executable),
        data_dir=tmp_path / "input",
        output=tmp_path / "output",
        config=tmp_path / "config.json",
        batch_size=4,
        max_new_tokens=100,
        limit=2,
        baseline=baseline,
        baseline_dataset_config="qa_entity_engine_code",
        base_url="http://127.0.0.1:18101/v1",
        endpoint_model="qwen3-4b-instruct-2507",
        api_key_file=tmp_path / "key",
        max_steps=2,
        epochs=1.5,
    )


def test_periodic_spec_contains_only_exam_messages_and_no_training_answers(tmp_path):
    data = tmp_path / "input"
    data.mkdir()
    item = question()
    (data / "exam.jsonl").write_text(json.dumps(item) + "\n")
    path = pipeline.write_periodic_spec(
        data, tmp_path / "spec.json", Path(sys.executable)
    )
    spec = json.loads(path.read_text())
    assert set(spec["sets"]) == {"exam"}
    assert spec["sets"]["exam"] == [
        {
            "id": item["id"],
            "messages": exam.build_messages(item),
            "max_new_tokens": 1024,
        }
    ]
    assert all("answer" not in row for row in spec["sets"]["exam"])
    assert "{input}" in spec["score_command"]
    assert "{output}" in spec["score_command"]


def test_periodic_schedule_is_forwarded_to_all_training_processes(tmp_path):
    args = arguments(tmp_path)
    args.limit = None
    args.periodic_eval_spec = tmp_path / "spec.json"
    args.eval_every_steps = 500
    args.eval_every_epochs = 5.0
    args.eval_batch_size = 4
    args.save_best_checkpoint = True
    baseline, jobs = pipeline.make_jobs(args, [0, 1, 2], tmp_path / "model")
    assert "--periodic-eval-spec" not in baseline.commands[0]
    for job in jobs:
        command = job.commands[0]
        assert "--save-best-checkpoint" in command
        for flag, value in [
            ("--periodic-eval-spec", str(args.periodic_eval_spec)),
            ("--eval-every-steps", "500"),
            ("--eval-every-epochs", "5.0"),
            ("--eval-batch-size", "4"),
        ]:
            assert command[command.index(flag) + 1] == value


def test_partial_smoke_does_not_save_best_using_an_incomplete_exam(tmp_path):
    args = arguments(tmp_path)
    args.periodic_eval_spec = tmp_path / "spec.json"
    args.eval_every_steps = 1
    args.eval_every_epochs = None
    args.eval_batch_size = 4
    args.save_best_checkpoint = True
    _, jobs = pipeline.make_jobs(args, [0], tmp_path / "model")
    for job in jobs:
        assert "--periodic-eval-spec" in job.commands[0]
        assert "--save-best-checkpoint" not in job.commands[0]


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--eval-every-steps", "-1"),
        ("--eval-every-epochs", "0"),
        ("--eval-every-epochs", "nan"),
        ("--eval-batch-size", "5"),
    ],
)
def test_invalid_periodic_schedule_rejected_before_gpu_inspection(flag, value):
    with pytest.raises(SystemExit) as exc:
        pipeline.main(
            ["--data-dir", "unused", "--gpus", "0", "--method", "lora", flag, value]
        )
    assert exc.value.code == 2


def test_python_symlink_is_not_resolved_out_of_isolated_environment(tmp_path):
    args = arguments(tmp_path)
    interpreter = tmp_path / ".venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    args.python = interpreter
    baseline, jobs = pipeline.make_jobs(args, [0, 1, 2], tmp_path / "model")
    assert baseline.commands[0][0] == str(interpreter)
    assert all(
        command[0] == str(interpreter) for job in jobs for command in job.commands
    )


@pytest.mark.parametrize("gpus", [[0], [2, 0], [2, 0, 1]])
def test_three_training_chains_gpu_env_and_final_checkpoint(tmp_path, gpus):
    args = arguments(tmp_path)
    baseline, jobs = pipeline.make_jobs(args, gpus, tmp_path / "model")
    assert baseline.env["CUDA_VISIBLE_DEVICES"] == str(gpus[0])
    assert "--checkpoint" not in baseline.commands[0]
    assert "qa_entity_engine_code" in baseline.commands[0]
    assert [job.name for job in jobs] == list(pipeline.DATASET_CONFIGS)
    for index, job in enumerate(jobs):
        assert job.env["CUDA_VISIBLE_DEVICES"] == str(gpus[index % len(gpus)])
        assert job.env["HF_HUB_OFFLINE"] == "1"
        training, prediction = job.commands
        assert training[0] == str(Path(sys.executable).absolute())
        assert training[training.index("-m") + 1] == "train.sft.knowledge_train"
        assert training[training.index("--max-steps") + 1] == "2"
        assert training[training.index("--epochs") + 1] == "1.5"
        output = training[training.index("--output") + 1]
        checkpoint = prediction[prediction.index("--checkpoint") + 1]
        assert checkpoint == str(Path(output) / "final")
        assert "--limit" in prediction


@pytest.mark.parametrize("gpus", [[0], [0, 2], [0, 1, 2]])
def test_queued_gpu_chains_keep_card_through_evaluation_and_reuse_first_free(
    tmp_path, monkeypatch, gpus
):
    now = [0]
    events = []
    finished = {}

    class Process:
        def __init__(self, command, **kwargs):
            name, step = command
            self.name, self.step = name, int(step)
            self.gpu = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
            self.end = now[0] + (4 if name == "a" else 1)
            events.append((name, self.step, self.gpu, now[0]))

        def poll(self):
            if now[0] < self.end:
                return None
            if self.step == 1:
                finished[self.name] = self.end
            return 0

    monkeypatch.setattr(pipeline.subprocess, "Popen", Process)
    monkeypatch.setattr(
        pipeline.time, "sleep", lambda _: now.__setitem__(0, now[0] + 1)
    )
    jobs = [
        pipeline.Job(
            name,
            [[name, "0"], [name, "1"]],
            {"CUDA_VISIBLE_DEVICES": str(gpus[index % len(gpus)])},
            tmp_path / name,
        )
        for index, name in enumerate(("a", "b", "c"))
    ]
    pipeline.run_jobs(jobs, poll_seconds=0.01)
    starts = {name: (gpu, start) for name, step, gpu, start in events if step == 0}
    for name, step, gpu, _ in events:
        assert gpu == starts[name][0]
    for gpu in map(str, gpus):
        intervals = sorted(
            (start, finished[name])
            for name, (card, start) in starts.items()
            if card == gpu
        )
        assert all(first[1] <= second[0] for first, second in pairwise(intervals))
    assert len([event for event in events if event[1] == 0 and event[3] == 0]) == len(
        gpus
    )
    if len(gpus) == 2:
        assert starts["c"][0] == str(gpus[1])
        assert starts["c"][1] < finished["a"]
    assert (
        json.loads((tmp_path / "c/gpu.json").read_text())["CUDA_VISIBLE_DEVICES"]
        == starts["c"][0]
    )


def test_endpoint_baseline_has_no_cuda_and_never_embeds_secret(tmp_path):
    args = arguments(tmp_path, "endpoint")
    args.api_key_file.write_text("dont-print-this-key")
    baseline, _ = pipeline.make_jobs(args, [0, 1, 2], tmp_path / "model")
    assert baseline.env["CUDA_VISIBLE_DEVICES"] == ""
    assert "--api-key-file" in baseline.commands[0]
    assert "dont-print-this-key" not in " ".join(baseline.commands[0])


def test_parallel_chains_then_sequential_evaluation_cpu_only(tmp_path):
    # 两条链的首步互等标记；只有真正并行启动才能成功。
    first, second = tmp_path / "first.marker", tmp_path / "second.marker"

    def program(own, other):
        return (
            "from pathlib import Path; import time; "
            f"Path({str(own)!r}).write_text('training'); "
            "deadline=time.monotonic()+5\n"
            f"while not Path({str(other)!r}).exists():\n"
            " if time.monotonic()>deadline: raise RuntimeError('not parallel')\n"
            " time.sleep(.01)\n"
        )

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    jobs = []
    for name, own, other in [("first", first, second), ("second", second, first)]:
        evaluation = f"from pathlib import Path; p=Path({str(own)!r}); assert p.read_text()=='training'; p.write_text('evaluated')"
        jobs.append(
            pipeline.Job(
                name,
                [
                    [sys.executable, "-c", program(own, other)],
                    [sys.executable, "-c", evaluation],
                ],
                env,
                tmp_path / name / "logs",
            )
        )
    pipeline.run_jobs(jobs, poll_seconds=0.01)
    assert first.read_text() == second.read_text() == "evaluated"


def test_failure_terminates_only_own_child_processes(tmp_path):
    marker = tmp_path / "owned-pid"
    sleeper = f"import os,time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30)"
    fail = (
        "import time; from pathlib import Path\n"
        f"while not Path({str(marker)!r}).exists(): time.sleep(.01)\n"
        "raise SystemExit(7)"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    jobs = [
        pipeline.Job(
            "sleeper", [[sys.executable, "-c", sleeper]], env, tmp_path / "sleeper"
        ),
        pipeline.Job(
            "failure", [[sys.executable, "-c", fail]], env, tmp_path / "failure"
        ),
    ]
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], env=env
    )
    try:
        before = time.monotonic()
        with pytest.raises(RuntimeError, match="退出码 7"):
            pipeline.run_jobs(jobs, poll_seconds=0.01)
        assert time.monotonic() - before < 10
        assert unrelated.poll() is None
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def fixture_input(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "qa.jsonl").write_text(
        json.dumps({"metadata": {"entity_id": "STRIKE"}}) + "\n"
    )
    (source / "config_manifests.json").write_text(
        json.dumps({name: {"files": ["qa.jsonl"]} for name in pipeline.DATASET_CONFIGS})
    )
    for name in predict.EXAM_FILES:
        (source / name).write_text(json.dumps(question()) + "\n")
    model = tmp_path / "model"
    model.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": str(model), "mode": "lora"}))
    return source, config


@pytest.mark.parametrize("baseline", ["offline", "endpoint"])
@pytest.mark.parametrize("method", ["lora", "full"])
@pytest.mark.parametrize("include_explanation", [True, False])
@pytest.mark.parametrize("gpu_string", ["0", "0,2", "0,1,2"])
def test_cli_full_plan_and_markdown_json_with_mocked_workers(
    tmp_path, monkeypatch, baseline, method, include_explanation, gpu_string
):
    source, config = fixture_input(tmp_path)
    original = json.loads(config.read_text())
    config.write_text(json.dumps({**original, "mode": method}))
    if not include_explanation:
        (source / "explanation_exam.jsonl").unlink()
    output = tmp_path / "result"
    key = tmp_path / "key"
    key.write_text("secret-must-not-leak")
    checks, batches = [], []
    monkeypatch.setattr(
        pipeline,
        "check_idle_gpus",
        lambda gpus: checks.append(gpus) or [{"index": index} for index in gpus],
    )

    def run_jobs(jobs):
        batches.append([job.name for job in jobs])
        rows, _ = exam.run_exam([question()], mock="perfect")
        for row in rows:
            row.update(predict.entity_tags(row["item"], {"STRIKE"}))
        summary = predict.summarize_results(rows)
        summary.update(wall_seconds=1.0, peak_cuda_allocated_bytes=1024**3)
        for job in jobs:
            target = output / job.name / "eval"
            target.mkdir(parents=True)
            if job.name != "base":
                checkpoint = output / job.name / "checkpoint"
                checkpoint.mkdir()
                (checkpoint / "training-report.json").write_text(
                    json.dumps(training_report())
                )
            (target / "summary.json").write_text(
                json.dumps(
                    {
                        "config": {},
                        "exams": {
                            path.stem: summary
                            for path in predict.default_exam_inputs(source)[0]
                        },
                    }
                )
            )

    monkeypatch.setattr(pipeline, "run_jobs", run_jobs)
    argv = [
        "--data-dir",
        str(source),
        "--gpus",
        gpu_string,
        "--method",
        method,
        "--config",
        str(config),
        "--python",
        sys.executable,
        "--output",
        str(output),
        "--max-steps",
        "2",
        "--baseline",
        baseline,
        "--api-key-file",
        str(key),
    ]
    assert pipeline.main(argv) == 0
    assert batches == (
        [["base"], list(pipeline.DATASET_CONFIGS)]
        if baseline == "offline"
        else [["base", *pipeline.DATASET_CONFIGS]]
    )
    assert len(checks) == (2 if baseline == "offline" else 1)
    assert all(gpus == pipeline.parse_gpus(gpu_string) for gpus in checks)
    report = json.loads((output / "summary.json").read_text())
    assert set(report["groups"]) == {"base", *pipeline.DATASET_CONFIGS}
    assert report["training"] == {
        name: training_report() for name in pipeline.DATASET_CONFIGS
    }
    assert report["plan"]["baseline_dataset_config"] == "qa_entity_engine_code"
    assert report["plan"]["method"] == method
    assert report["plan"]["gpu_pool"] == pipeline.parse_gpus(gpu_string)
    assert report["plan"]["skipped_optional_exams"] == (
        [] if include_explanation else ["explanation_exam.jsonl"]
    )
    assert set(report["groups"]["base"]["exams"]) == (
        {"exam", "explanation_exam"} if include_explanation else {"exam"}
    )
    markdown = (output / "summary.md").read_text()
    assert "1/1" in markdown and "分母" in markdown
    assert "training_entity_seen" in markdown and "content_scope" in markdown
    assert "## 训练汇总" in markdown and "supervised tok/s" in markdown
    assert "secret-must-not-leak" not in (output / "plan.json").read_text()
    with pytest.raises(SystemExit):
        pipeline.main(argv)


def test_cli_busy_preflight_starts_no_children(tmp_path, monkeypatch):
    source, config = fixture_input(tmp_path)

    def busy(gpus):
        raise ValueError("GPU 0 未空闲")

    monkeypatch.setattr(pipeline, "check_idle_gpus", busy)
    monkeypatch.setattr(
        pipeline,
        "wait_for_idle_gpus",
        lambda *args: pytest.fail("初始忙卡预检不得等待"),
    )
    monkeypatch.setattr(
        pipeline, "run_jobs", lambda *args: pytest.fail("不得启动子进程")
    )
    output = tmp_path / "result"
    with pytest.raises(SystemExit) as caught:
        pipeline.main(
            [
                "--data-dir",
                str(source),
                "--gpus",
                "0,1,2",
                "--method",
                "lora",
                "--config",
                str(config),
                "--python",
                sys.executable,
                "--output",
                str(output),
            ]
        )
    assert caught.value.code == 2 and not output.exists()
