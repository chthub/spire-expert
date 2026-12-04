import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from train.sft.knowledge import stability_analysis as stability


@pytest.mark.parametrize(
    ("reply", "gold", "ok"),
    [
        ('{"答案":"是"}', True, True),
        ('{"答案":"否"}', False, True),
        ('{"答案":true}', True, True),
        ('{"答案":false}', False, True),
        ('{"answer":"NO","reason":"ignored"}', False, True),
        ('{"Answer":"是的"}', True, True),
        ('{"答案":"不是"}', False, True),
        ('{"答案":1}', True, False),
        ('{"答案":0}', False, False),
        ('{"答案":"否"}', True, False),
        ('{"答案":"是/否"}', False, False),
        ('{"答案":"否，因为其他原因"}', False, False),
        ('{"答案":" 是。 "}', True, True),
        ('{"答案":"是?"}', True, False),
        ('```json\n{"答案":"否"}\n```', False, True),
        ("答案：false", False, True),
        ("Final Answer: 3", 3, True),
        ('{"答案":"3"}', 3, True),
        ('{"答案":"3点"}', 3, False),
        ('{"答案":NaN}', 3, False),
        ('{"答案":1e999}', 3, False),
        ('{"答案":false}（笑）', False, False),
        ('[1,"3"]', [1, 3], True),
        ("[true,3]", [1, 3], False),
        ("[3,1]", [1, 3], False),
        ("整段解释提到了正确值3，但最终说4", 3, False),
        ("整段长说明中包含虚无", "虚无", False),
        ("甲。乙。", "甲。乙。", True),
        ("甲。 乙。", "甲。乙。", False),
        ('{"question":1}', 1, True),
        ('{"question":1}', 2, False),
        ('{"question":0}', False, False),
        ('{"question":false}', False, True),
        ('{"question":false}', 0, False),
        ('{"question":[1,3]}', [1, 3], False),
        ('{"x":{"答案":3}}', 3, False),
        ('{"x":1,"y":2}', 1, False),
        (
            '{"答案":"每当你被攻击时，对攻击者造成3点伤害"}',
            "每当你被攻击时，对攻击者造成3点伤害。",
            True,
        ),
        (
            '{"答案":"对攻击者造成3点伤害"}',
            "每当你被攻击时，对攻击者造成3点伤害。",
            False,
        ),
        (
            '{"答案":"每当你被攻击时，对攻击者造成4点伤害"}',
            "每当你被攻击时，对攻击者造成3点伤害。",
            False,
        ),
        ("甲。。", "甲。", False),
        ("甲?", "甲", False),
        ("甲!", "甲", False),
        ("Dr.", "Dr", False),
    ],
)
def test_literal_policy(reply, gold, ok):
    extracted = stability.extract_literal(reply)
    matched = (
        extracted["status"] == "unique"
        and stability.literal_equal(extracted["value"], gold)[0]
    )
    assert matched is ok


@pytest.mark.parametrize("gold", [True, False, 1, 2])
def test_no_gold_guided_candidate_selection(gold):
    text = "答案：1\n最终答案：2"
    assert stability.extract_literal(text)["status"] == "ambiguous"
    assert (
        stability.extract_literal('{"答案":true,"answer":false}')["status"]
        == "ambiguous_object"
    )
    assert (
        stability.extract_literal("答案：[1]\n最终答案：[true]")["status"]
        == "ambiguous"
    )
    assert gold in (True, False, 1, 2)


def test_unknown_scalar_and_punctuation_never_select_by_gold():
    scalar = stability.extract_literal('{"question":1}')
    assert scalar["value"] == 1
    assert "unique_scalar_object_unknown_key" in scalar["tags"]
    assert stability.literal_equal(scalar["value"], 1)[0]
    assert not stability.literal_equal(scalar["value"], 0)[0]
    for text in (
        '{"x":1,"y":2}',
        '{"x":1,"y":1}',
        '{"答案":1,"answer":2}',
        '{"q":1,"q":2}',
        '答案：{"q":1,"q":2}',
    ):
        assert stability.extract_literal(text)["status"] == "ambiguous_object"
    assert (
        stability.extract_literal('答案："甲。"\n最终答案："甲"')["status"]
        == "ambiguous"
    )
    explicit = stability.extract_literal('{"answer":1,"reason":2}')
    assert explicit["value"] == 1
    assert not stability.literal_equal(explicit["value"], 2)[0]


def test_unclosed_twig_string_and_closed_array_fragment_not_auto_repaired():
    gold = "树枝史莱姆（小）。 " + " ".join(
        f"A{a}：初始生命{7 if a < 8 else 8}—{11 if a < 8 else 12}；出生格挡0。"
        for a in range(11)
    )
    text = '{"答案": "树枝史莱姆（小）的完整效果是：' + gold
    assert gold in text
    assert stability.extract_literal(text)["status"] == "invalid_structured_reply"
    assert (
        stability.extract_literal('{"答案":[7,11]')["status"]
        == "invalid_structured_reply"
    )
    assert stability.extract_literal("[7,11]")["value"] == [7, 11]


def test_consistent_repeated_literals_and_choice_ambiguity():
    assert stability.extract_literal("答案：1\n最终答案：1.0")["status"] == "unique"
    assert (
        stability.extract_literal('答案：" Ａ "\n最终答案："A"')["status"] == "unique"
    )
    choices = {"A": "甲", "B": "乙"}
    assert stability.literal_equal("乙", "B", choices)[0]
    assert not stability.literal_equal("A或B", "B", choices)[0]
    assert not stability.literal_equal("同名", "A", {"A": "同名", "B": "同名"})[0]


def test_zero_filter_does_not_remove_bool_false_or_ordinary_zero():
    assert stability.cohorts({"question_type": "upgrade", "answer": 0}) == ["all"]
    assert "exclude_zero_change" in stability.cohorts(
        {"question_type": "number", "answer": 0}
    )
    assert "exclude_zero_change" in stability.cohorts(
        {"question_type": "hp_boundary", "answer": False}
    )
    assert "boolean" in stability.cohorts(
        {"question_type": "hp_boundary", "answer": False}
    )
    assert "nonzero_change" in stability.cohorts(
        {"question_type": "hp_change", "answer": -3}
    )


def test_episode_observed_interval_and_recovery():
    points = [
        {"step": s, "strict": v, "total": 2000}
        for s, v in [(500, 100), (1000, 0), (1500, 2), (2000, 200), (2500, 0)]
    ]
    zeros = stability.episodes(points, "strict", 0)
    assert zeros[0]["last_previous_eval_step"] == 500
    assert zeros[0]["first_observed_step"] == 1000
    assert zeros[0]["recovery_step"] == 1500
    assert zeros[1]["recovery_step"] is None
    near = stability.episodes(points, "strict", 0.01)
    assert near[0]["recovery_step"] == 2000


def test_joint_spikes_are_not_just_grad_norm_above_clip():
    rows = [{"step": 25 * (i + 1), "loss": 0.2, "grad_norm": 2.0} for i in range(20)]
    assert stability.joint_spikes(rows) == []
    rows.append({"step": 525, "loss": 0.5, "grad_norm": 25.0})
    spikes = stability.joint_spikes(rows)
    assert spikes[0]["step"] == 525
    assert spikes[0]["loss_ratio"] == 2.5
    assert spikes[0]["grad_ratio"] == 12.5
    event = {"last_previous_eval_step": 500, "first_observed_step": 1000}
    context = stability.event_context(event, rows, spikes)
    assert context["joint_spike_steps_in_interval"] == [525]
    assert context["both_medians_at_least_2x"] is True


def test_read_training_args_cpu_only_and_no_weights(tmp_path, monkeypatch):
    path = tmp_path / "training_args.bin"
    path.touch()
    seen = []

    def fake_run(command, **kwargs):
        seen.append((command, kwargs))
        return SimpleNamespace(
            stdout=json.dumps(
                {
                    str(path): {
                        "lr_scheduler_type": "constant",
                        "warmup_steps": 0,
                        "warmup_ratio": 0,
                        "max_grad_norm": 1,
                    }
                }
            )
        )

    monkeypatch.setattr(stability.subprocess, "run", fake_run)
    args = stability.read_saved_arguments([path])
    assert args[str(path)]["lr_scheduler_type"] == "constant"
    assert seen[0][1]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert "--no-sync" in seen[0][0]
    assert "map_location='cpu'" in stability.ARG_SCRIPT
    with pytest.raises(ValueError, match="元数据"):
        stability.read_saved_arguments([tmp_path / "model.safetensors"])
    assert len(seen) == 1


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


@pytest.fixture
def experiment(tmp_path):
    items = [
        {
            "id": "q0",
            "category": "cards",
            "question_type": "upgrade",
            "question": "差0",
            "answer": 0,
        },
        {
            "id": "q1",
            "category": "monsters",
            "question_type": "hp_change",
            "question": "差3",
            "answer": 3,
        },
        {
            "id": "q2",
            "category": "monsters",
            "question_type": "hp_boundary",
            "question": "判断否",
            "answer": False,
        },
        {
            "id": "q3",
            "category": "cards",
            "question_type": "rule",
            "question": "判断是",
            "answer": True,
        },
        {
            "id": "q4",
            "category": "cards",
            "question_type": "attribute",
            "question": "类型",
            "answer": "B",
            "choices": {"A": "攻击牌", "B": "能力牌"},
        },
        {
            "id": "q5",
            "category": "cards",
            "question_type": "effect",
            "question": "介绍",
            "answer": "甲。乙。",
        },
        {
            "id": "q6",
            "category": "cards",
            "question_type": "number",
            "question": "零费用",
            "answer": 0,
        },
        {
            "id": "q7",
            "category": "monsters",
            "question_type": "hp_values",
            "question": "全部值",
            "answer": [1, 3],
        },
    ]
    mid = [items[2], items[6]]
    data = tmp_path / "input"
    data.mkdir()
    for name, rows in [("exam.jsonl", items), ("mid_exam.jsonl", mid)]:
        (data / name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    scorer = data / "scoring/knowledge_exam.py"
    scorer.parent.mkdir()
    scorer.write_text('raise RuntimeError("not imported")\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    put(
        data / "freeze_manifest.json",
        {
            "files": {
                name: {"sha256": sha(data / name)}
                for name in ("exam.jsonl", "scoring/knowledge_exam.py")
            }
        },
    )
    put(
        data / "mid_exam_manifest.json",
        {
            "size": 2,
            "source_sha256": sha(data / "exam.jsonl"),
            "mid_sha256": sha(data / "mid_exam.jsonl"),
            "selected_ids": ["q2", "q6"],
        },
    )
    return tmp_path, items, mid


def publish(root, items, name, phase, rows, marker=None, kind="full"):
    folder = root / "evaluations" / ("mid" if phase == "mid-select" else "full") / name
    folder.mkdir(parents=True)
    raw = []
    graded = []
    for item, (text, strict, loose) in zip(items, rows, strict=True):
        r = {
            "id": item["id"],
            "content": text,
            "messages": [
                {"role": "user", "content": json.dumps({"question": item["question"]})}
            ],
            "finish_reason": "stop",
        }
        raw.append(r)
        graded.append(
            {
                **r,
                "item": item,
                "strict": {"correct": strict},
                "loose": {"correct": loose},
            }
        )
    for filename, entries in [
        ("predictions.jsonl", raw),
        ("summary.graded.jsonl", graded),
    ]:
        (folder / filename).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in entries)
        )
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    qfile = "mid_exam.jsonl" if phase == "mid-select" else "exam.jsonl"
    summary = {
        "complete": True,
        "phase": phase,
        "expected": len(items),
        "observed": len(items),
        "kind": kind,
        "snapshot": marker,
        "input_sha256": sha(root / "input" / qfile),
        "scoring_sha256": sha(root / "input/scoring/knowledge_exam.py"),
        "base_loose_version": "retention-extract-v2",
        "typed_wrapper_version": "full-r1-typed-wrapper-v1",
        "strict": stability.metric(
            sum(r["strict"]["correct"] for r in graded), len(items)
        ),
        "loose": stability.metric(
            sum(r["loose"]["correct"] for r in graded), len(items)
        ),
    }
    put(folder / "summary.json", summary)
    put(
        folder / "DONE.json",
        {
            "status": "completed",
            "summary": str(folder / "summary.json"),
            "input_sha256": summary["input_sha256"],
        },
    )
    return folder


def training(root, mid, run, nonfinite=False):
    logs = [
        {
            "step": s,
            "loss": v,
            "grad_norm": 2.0,
            "learning_rate": 0.0002,
            "epoch": s / 100,
        }
        for s, v in [(25, 0.8), (50, 0.6), (75, 0.4), (100, 0.3)]
    ]
    if nonfinite:
        logs[1]["loss"] = float("nan")
    report = {
        "status": "completed",
        "optimizer_steps": 100,
        "losses": [r["loss"] for r in logs],
        "config": {"learning_rate": 0.0002},
        "runtime_seconds": {"training": 120, "total": 130},
        "checkpointing": {"every_optimizer_steps": 50},
    }
    put(root / run / "training-report.json", report)
    for step in (50, 100):
        put(
            root / run / f"checkpoint-{step}/trainer_state.json",
            {
                "global_step": step,
                "log_history": [r for r in logs if r["step"] <= step],
            },
        )
        marker = {"run_dir": str(root / run), "global_step": step, "epoch": step / 100}
        replies = (
            [('{"答案":"否"}', False, True), ("费用为0", False, True)]
            if step == 50
            else [('{"答案":false}', True, True), ('{"答案":0}', True, True)]
        )
        publish(
            root, mid, f"{run}-{step}", "mid-select", replies, marker, kind="adapter"
        )
    path = root / run / "checkpoint-100/training_args.bin"
    path.write_bytes(b"trusted-test-metadata")
    (root / (run + ".log")).write_text(
        "progress\r" + "\n".join(repr(r) for r in logs) + "\n"
    )
    return str(path), {
        "logging_steps": 25,
        "lr_scheduler_type": "constant",
        "learning_rate": 0.0002,
        "warmup_ratio": 0,
        "warmup_steps": 0,
        "max_grad_norm": 1,
        "logging_nan_inf_filter": False,
        "eval_strategy": "no",
    }


def full_rows():
    return [
        ('{"答案":0}', True, True),
        ('{"答案":"3"}', False, True),
        ('{"answer":"NO","reason":"ignored"}', False, False),
        ('{"答案":"是"}', False, True),
        ('{"答案":"能力牌"}', False, True),
        ("甲。乙。", False, True),
        ('{"答案":0}', True, True),
        ("[1,3]", False, True),
    ]


def test_end_to_end_original_scores_preserved_and_new_counts(experiment):
    root, items, mid = experiment
    args = dict(training(root, mid, run) for run in stability.RUNS)
    for run in stability.GROUPS:
        publish(
            root,
            items,
            "baseline-queued" if run == "baseline" else run,
            "full-eval",
            full_rows(),
            kind="baseline" if run == "baseline" else "full",
        )
    before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root / "evaluations").rglob("*.jsonl")
    }
    result = stability.collect(root, saved_arguments=args)
    assert result["status"] == "complete"
    assert result["input"]["removed_zero_change"] == 1
    assert result["input"]["exclude_zero_change_denominator"] == 7
    for full in result["full_scores"].values():
        assert full["cohorts"]["all"]["strict"]["correct"] == 2
        assert full["cohorts"]["all"]["loose"]["correct"] == 7
        assert full["cohorts"]["all"]["content_supplement"]["correct"] == 8
        assert full["cohorts"]["all"]["added_vs_original_loose"] == 1
        assert full["cohorts"]["exclude_zero_change"]["strict"]["total"] == 7
        assert full["cohorts"]["boolean"]["content_supplement"]["correct"] == 2
        assert full["boolean_alias_counts"]["是"]["original_loose_correct"] == 1
        assert full["boolean_alias_counts"]["是"]["added"] == 0
        assert full["boolean_alias_counts"]["no"]["added"] == 1
    assert all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == v for p, v in before.items()
    )
    stability.emit(result, root / "stability/analysis")
    written = json.loads((root / "stability/analysis/RESULTS.json").read_text())
    assert written["supplement_policy"]["version"] == stability.CONTENT_VERSION
    with (root / "stability/analysis/timeline.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20
    assert rows[0]["mid_strict_correct"] == ""
    assert rows[1]["mid_strict_correct"] == "0"
    for run in stability.RUNS:
        ElementTree.parse(root / "stability/analysis" / f"{run}.svg")
    with (root / "stability/analysis/scores.csv").open() as f:
        score_rows = list(csv.DictReader(f))
    assert len(score_rows) == 24
    overview = ElementTree.parse(root / "stability/analysis/overview.svg").getroot()
    assert overview.attrib["height"] == "3600"
    assert len(overview) == 5


def test_ambiguous_content_is_not_newly_credited(experiment):
    root, items, mid = experiment
    args = dict(training(root, mid, run) for run in stability.RUNS)
    rows = full_rows()
    rows[2] = ("答案：false\n最终答案：true", False, False)
    publish(root, items, "baseline-queued", "full-eval", rows, kind="baseline")
    result = stability.collect(root, saved_arguments=args)
    scores = result["full_scores"]["baseline"]
    assert scores["cohorts"]["all"]["loose"]["correct"] == 7
    assert scores["cohorts"]["all"]["content_supplement"]["correct"] == 7
    assert scores["extraction_status_counts"]["ambiguous"] == 1
    assert result["supplement_added_evidence"] == []


def test_unique_scalar_already_in_original_loose_not_double_counted(experiment):
    root, items, mid = experiment
    args = dict(training(root, mid, run) for run in stability.RUNS)
    rows = full_rows()
    rows[1] = ('{"question":3}', False, True)
    rows[2] = ('{"答案":false}', True, True)
    publish(root, items, "baseline-queued", "full-eval", rows, kind="baseline")
    result = stability.collect(root, saved_arguments=args)
    scores = result["full_scores"]["baseline"]
    assert scores["cohorts"]["all"]["loose"]["correct"] == 8
    assert scores["cohorts"]["all"]["content_supplement"]["correct"] == 8
    assert scores["cohorts"]["all"]["added_vs_original_loose"] == 0
    assert (
        scores["normalization_flags_among_literal_matches"][
            "unique_scalar_object_unknown_key"
        ]
        == 1
    )
    assert result["supplement_added_evidence"] == []


def test_no_score_for_missing_full_group(experiment):
    root, _, mid = experiment
    args = dict(training(root, mid, run) for run in stability.RUNS)
    result = stability.collect(root, saved_arguments=args)
    assert result["status"] == "partial" and result["full_completed"] == 0
    assert result["full_scores"] == {}


def test_nonfinite_logs_are_explicit_not_silently_zeroed(experiment):
    root, _, mid = experiment
    args = dict(
        training(root, mid, run, nonfinite=run == "lora_entity_3e")
        for run in stability.RUNS
    )
    result = stability.collect(root, saved_arguments=args)
    assert result["training"]["lora_entity_3e"]["nonfinite_steps"] == [50]
    stability.emit(result, root / "stability/analysis")
    exported = json.loads((root / "stability/analysis/RESULTS.json").read_text())
    assert exported["training"]["lora_entity_3e"]["train_logs"][1]["loss"] == "NaN"
    assert math.isnan(result["training"]["lora_entity_3e"]["train_logs"][1]["loss"])


def test_stdout_disagreement_refuses_silent_step_inference(experiment):
    root, _, mid = experiment
    args = dict(training(root, mid, run) for run in stability.RUNS)
    path = root / "lora_qa_3e.log"
    path.write_text(path.read_text().replace("'loss': 0.8", "'loss': 0.7"))
    with pytest.raises(ValueError, match="stdout"):
        stability.collect(root, saved_arguments=args)


def scan_setup(root):
    split_dir = root / "stability/input"
    split_dir.mkdir(parents=True)
    (split_dir / "qa_validation.jsonl").write_text('{"id":"heldout"}\n')
    put(
        split_dir / "split_manifest.json",
        {
            "qa_validation_rows": 1,
            "qa_train_rows": 7,
            "train_validation_id_intersection": 0,
            "files": {
                "qa_validation.jsonl": {
                    "sha256": hashlib.sha256(
                        (split_dir / "qa_validation.jsonl").read_bytes()
                    ).hexdigest()
                }
            },
        },
    )
    for run in stability.SCAN_RUNS:
        put(
            root / "stability/configs" / f"{run}.json",
            {
                "learning_rate": 0.0001,
                "warmup_ratio": 0.05,
                "warmup_steps": 0,
                "lr_scheduler_type": "cosine",
                "lora_r": 16 if run.startswith("r16") else 64,
            },
        )


def scan_training(root, run, complete=False, nonfinite=False):
    logs = [
        {
            "step": 25,
            "epoch": 0.025,
            "loss": 0.8,
            "grad_norm": 3.0,
            "learning_rate": 0.00005,
        },
        {
            "step": 500,
            "epoch": 0.5,
            "loss": 0.4,
            "grad_norm": 2.0,
            "learning_rate": 0.00005,
        },
        {"step": 500, "epoch": 0.5, "eval_loss": 0.3},
        {
            "step": 1000,
            "epoch": 1.0,
            "loss": 0.2,
            "grad_norm": 1.0,
            "learning_rate": 0.0,
        },
        {"step": 1000, "epoch": 1.0, "eval_loss": float("nan") if nonfinite else 0.25},
    ]
    for step in (500, 1000):
        directory = root / "stability" / run / f"checkpoint-{step}"
        put(
            directory / "trainer_state.json",
            {
                "global_step": step,
                "max_steps": 1000,
                "log_history": [row for row in logs if row["step"] <= step],
            },
        )
        put(
            directory / "snapshot-ready.json",
            {
                "global_step": step,
                "kind": "adapter",
                "run_dir": str(root / "stability" / run),
                "epoch": step / 1000,
            },
        )
        (directory / "training_args.bin").write_bytes(b"trusted-test-metadata")
    if complete:
        put(
            root / "stability" / run / "training-report.json",
            {"status": "completed", "optimizer_steps": 1000},
        )
    return str(root / "stability" / run / "checkpoint-1000/training_args.bin"), {
        "learning_rate": 0.0001,
        "warmup_steps": 0,
        "warmup_ratio": 0.05,
        "lr_scheduler_type": "cosine",
        "max_grad_norm": 1,
        "logging_steps": 25,
    }


def scan_publish(root, items, run, step=500, full=False, rows=None):
    marker = {
        "run_dir": str(root / "stability" / run),
        "global_step": step,
        "epoch": step / 1000,
    }
    if rows is None:
        rows = [('{"答案":false}', True, True), ('{"答案":0}', True, True)]
    phase = "full-eval" if full else "mid-select"
    folder = publish(
        root,
        items,
        run if full else f"{run}-{step}",
        phase,
        rows,
        marker=None if full else marker,
        kind="full" if full else "adapter",
    )
    target = root / "stability/evaluations" / ("full" if full else "mid") / folder.name
    target.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(target)
    done = json.loads((target / "DONE.json").read_text())
    done["summary"] = str(target / "summary.json")
    put(target / "DONE.json", done)
    if full:
        summary = json.loads((target / "summary.json").read_text())
        summary["source_adapter"] = str(root / "stability" / run / f"checkpoint-{step}")
        put(target / "summary.json", summary)
    return target


def test_scan_partial_native_qa_loss_and_missing_closed_are_separate(experiment):
    root, _, _ = experiment
    scan_setup(root)
    args = dict([scan_training(root, stability.SCAN_RUNS[0])])
    result = stability.collect_scans(root, saved_arguments=args)
    data = result["training"][stability.SCAN_RUNS[0]]
    assert result["status"] == "partial"
    assert data["warmup_steps"] == 50
    assert data["observed_optimizer_steps"] == 1000
    assert data["expected_native_points"] == [500, 1000]
    assert data["qa_eval_loss_history"][-1]["eval_loss"] == 0.25
    assert data["mid_summary"]["latest_evaluated"] is None
    assert data["mid_summary"]["loose_peak"] is None
    assert (
        data["mid_summary"]["raw_point_trends"]["strict"]["strictly_increasing"] is None
    )
    assert (
        result["training"][stability.SCAN_RUNS[-1]]["observed_optimizer_steps"] is None
    )
    old_target = root / "stability/analysis/RESULTS.json"
    old_target.parent.mkdir(parents=True, exist_ok=True)
    old_target.write_text("old six groups protected")
    target = root / "stability/analysis/scans"
    stability.emit_scans(result, target)
    assert old_target.read_text() == "old six groups protected"
    with (target / "mid.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["strict"] == "" and row["loose"] == "" for row in rows)
    with (target / "timeline.csv").open() as stream:
        timeline = list(csv.DictReader(stream))
    assert any(row["qa_eval_loss"] == "0.25" for row in timeline)
    for run in stability.SCAN_RUNS:
        tree = ElementTree.parse(target / f"{run}.svg")
        assert "待评" in "".join(tree.getroot().itertext())
    assert len(ElementTree.parse(target / "overview.svg").getroot()) == 4


def test_scan_true_zero_length_repetition_and_type_are_observed_not_missing(experiment):
    root, _, mid = experiment
    scan_setup(root)
    run = stability.SCAN_RUNS[0]
    args = dict([scan_training(root, run)])
    folder = scan_publish(
        root,
        mid,
        run,
        rows=[("（笑）" * 4, False, False), ('{"答案":"0"}', False, True)],
    )
    for name in ("predictions.jsonl", "summary.graded.jsonl"):
        rows = [json.loads(line) for line in (folder / name).read_text().splitlines()]
        rows[0]["finish_reason"] = "length"
        (folder / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    result = stability.collect_scans(root, saved_arguments=args)
    score = result["training"][run]["mid_summary"]
    assert score["latest_evaluated"]["strict"] == 0
    assert score["latest_evaluated"]["loose"] == 1
    assert score["final_checkpoint"] is None
    counts = score["latest_observed_protocol"]["counts"]
    assert counts["json_parse_error"] == 1
    assert counts["length"] == 1 and counts["repetition_signal"] == 1
    assert counts["json_object"] == 1 and counts["typed_protocol"] == 0
    assert counts["answer_type_error"] == 1
    assert score["first_strict_zero_at_terminal_observation_with_no_followup"] is True
    stability.emit_scans(result, root / "stability/analysis/scans")
    with (root / "stability/analysis/scans/mid.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["run"] == run]
    assert rows[0]["strict"] == "0" and rows[1]["strict"] == ""
    with (root / "stability/analysis/scans/summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["latest_strict"] == "0" and rows[0]["final_strict"] == ""


def test_scan_raw_monotonicity_peak_and_drawdown_no_smoothing():
    points = [
        {"step": step, "strict": strict, "loose": loose, "total": 2000, "protocol": {}}
        for step, strict, loose in [
            (500, 10, 1000),
            (1000, 15, 1200),
            (1500, 0, 900),
            (2000, 2, 1100),
        ]
    ]
    score = stability.scan_score_summary(points, 2000, 2000)
    assert score["loose_peak"]["correct"] == 1200
    assert score["loose_peak"]["step"] == 1000
    assert score["drawdown_peak_to_final"] == stability.metric(100, 2000)
    assert score["max_peak_to_trough_drawdown"]["correct"] == 300
    assert score["max_peak_to_trough_drawdown"]["peak_step"] == 1000
    assert score["max_peak_to_trough_drawdown"]["trough_step"] == 1500
    assert score["raw_point_trends"]["loose"]["strictly_increasing"] is False
    assert score["raw_point_trends"]["loose"]["nondecreasing"] is False
    assert score["raw_point_trends"]["loose"]["increases"] == 2
    assert score["raw_point_trends"]["loose"]["decreases"] == 1
    assert score["first_strict_zero_step"] == 1500
    assert score["first_positive_after_zero_step"] == 2000
    assert score["first_strict_zero_at_terminal_observation_with_no_followup"] is False
    assert (
        stability.scan_score_summary(points[:1], 2000, 2000)[
            "max_peak_to_trough_drawdown"
        ]
        is None
    )
    assert (
        stability.scan_score_summary([], 2000, 2000)["drawdown_peak_to_latest"] is None
    )


def test_scan_refresh_all_final_full_same_cohorts_and_separate_objects(experiment):
    root, items, mid = experiment
    scan_setup(root)
    args = {}
    for run in stability.SCAN_RUNS:
        path, value = scan_training(root, run, complete=True)
        args[path] = value
        scan_publish(root, mid, run, 500)
        scan_publish(root, mid, run, 1000)
        scan_publish(root, items, run, 1000, full=True, rows=full_rows())
    result = stability.collect_scans(root, saved_arguments=args)
    assert result["status"] == "complete"
    assert result["full_completed"] == 4
    assert result["selection"]["status"] == "ready_for_human_collapse_review"
    assert result["selection"]["selected_run"] is None
    assert result["selection"]["early_stop_rule"] is None
    assert {
        row["step"] for row in result["selection"]["ranked_by_observed_final_loose"]
    } == {1000}
    assert result["object_identity"]["reviewed40"]["run"] == "full_qa_3e"
    assert result["object_identity"]["future_game_model"] is None
    for run in stability.SCAN_RUNS:
        full = result["full_scores"][run]
        assert full["final_source_verified"] is True
        assert full["cohorts"]["exclude_zero_change"]["strict"]["total"] == 7
        assert full["cohorts"]["all"]["loose"]["correct"] == 7
        assert full["cohorts"]["all"]["content_supplement"]["correct"] == 8
    stability.emit_scans(result, root / "stability/analysis/scans")
    with (root / "stability/analysis/scans/full-scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    assert {row["status"] for row in rows} == {"completed"}


def test_scan_rejects_nonfinal_full_and_corrupt_frozen_mid(experiment):
    root, items, mid = experiment
    scan_setup(root)
    run = stability.SCAN_RUNS[0]
    args = dict([scan_training(root, run)])
    folder = scan_publish(root, items, run, 500, full=True, rows=full_rows())
    with pytest.raises(ValueError, match="末步source_adapter"):
        stability.collect_scans(root, saved_arguments=args)
    (folder / "DONE.json").unlink()
    folder = scan_publish(root, mid, run, 500)
    summary = json.loads((folder / "summary.json").read_text())
    summary["input_sha256"] = "wrong"
    put(folder / "summary.json", summary)
    with pytest.raises(ValueError, match="SHA"):
        stability.collect_scans(root, saved_arguments=args)


def test_scan_split_hash_guard_and_nonfinite_native_are_explicit(experiment):
    root, _, _ = experiment
    scan_setup(root)
    args = dict([scan_training(root, stability.SCAN_RUNS[0], nonfinite=True)])
    result = stability.collect_scans(root, saved_arguments=args)
    data = result["training"][stability.SCAN_RUNS[0]]
    assert data["nonfinite_qa_eval_steps"] == [1000]
    stability.emit_scans(result, root / "stability/analysis/scans")
    exported = json.loads((root / "stability/analysis/scans/RESULTS.json").read_text())
    assert (
        exported["training"][stability.SCAN_RUNS[0]]["qa_eval_loss_history"][-1][
            "eval_loss"
        ]
        == "NaN"
    )
    (root / "stability/input/qa_validation.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="SHA"):
        stability.collect_scans(root, saved_arguments=args)


def test_original_peak_annotations_and_recovery_best_final_remain_distinct(experiment):
    root, _, mid = experiment
    args = dict(training(root, mid, run) for run in stability.RUNS)
    result = stability.collect(root, saved_arguments=args)
    data = result["training"]["lora_entity_3e"]
    assert data["observed_peaks"]["loss"]["step"] == 25
    assert data["observed_peaks"]["grad_norm"]["step"] == 25
    assert data["post_zero_status"] == "recovery_observed"
    assert data["best_mid"]["step"] == 100
    assert data["final_mid"]["step"] == 100
    svg = stability.run_svg("lora_entity_3e", data)
    assert "peak 25: 0.8" in svg
    assert "best step 100: 2/2" in svg and "final step 100: 2/2" in svg


def test_scans_cli_dispatch_is_separate_from_originals(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        stability,
        "collect_scans",
        lambda root: {"status": "partial", "full_completed": 0, "training": {}},
    )
    monkeypatch.setattr(
        stability, "emit_scans", lambda result, target: calls.append(target)
    )
    monkeypatch.setattr(
        stability,
        "collect",
        lambda root: pytest.fail("must not read/overwrite old results"),
    )
    assert stability.main(["--scope", "scans", "--root", str(tmp_path)]) == 0
    assert calls == [tmp_path / "stability/analysis/scans"]


def test_scan_alias_final_is_deduplicated_even_with_nonfinite_history(experiment):
    root, _, _ = experiment
    scan_setup(root)
    run = stability.SCAN_RUNS[0]
    scan_training(root, run, nonfinite=True)
    original = root / "stability" / run / "checkpoint-1000"
    final = original.parent / "final"
    final.mkdir()
    for name in ("trainer_state.json", "snapshot-ready.json", "training_args.bin"):
        (final / name).write_bytes((original / name).read_bytes())
    entries = stability.scan_native(root.resolve(), run)
    assert sorted(entries) == [500, 1000]
    assert entries[1000]["directory"].name == "final"
    assert entries[1000]["state_directory"] == original


@pytest.mark.parametrize("final_has_args", [False, True])
def test_completed_scan_weights_only_final_uses_same_step_native_state(
    experiment, final_has_args
):
    root, _, _ = experiment
    scan_setup(root)
    run = stability.SCAN_RUNS[0]
    args = dict([scan_training(root, run, complete=True)])
    native = root / "stability" / run / "checkpoint-1000"
    final = native.parent / "final"
    final.mkdir()
    marker = json.loads((native / "snapshot-ready.json").read_text())
    marker.update(phase="final", checkpoint=str(final))
    put(final / "snapshot-ready.json", marker)
    (final / "adapter_model.safetensors").write_bytes(b"weights-never-loaded")
    if final_has_args:
        (final / "training_args.bin").write_bytes(
            (native / "training_args.bin").read_bytes()
        )
    assert not (final / "trainer_state.json").exists()
    entries = stability.scan_native(root.resolve(), run)
    assert sorted(entries) == [500, 1000]
    assert entries[1000]["directory"] == final
    assert entries[1000]["state_directory"] == native
    assert entries[1000]["arguments_path"] == native / "training_args.bin"
    result = stability.collect_scans(root, saved_arguments=args)
    data = result["training"][run]
    assert data["training_complete"] is True
    assert data["observed_optimizer_steps"] == 1000
    assert data["observed_native_steps"] == [500, 1000]
    assert data["last_training_log"]["loss"] == 0.2
    assert data["qa_eval_loss_history"][-1]["eval_loss"] == 0.25
    assert data["sources"]["trainer_state"]["path"].endswith(
        "checkpoint-1000/trainer_state.json"
    )
    assert data["sources"]["training_args"]["path"].endswith(
        "checkpoint-1000/training_args.bin"
    )
    sources = data["sources"]["native_points"]["1000"]
    assert sources["marker"]["path"].endswith("final/snapshot-ready.json")
    assert sources["trainer_state_marker"]["path"].endswith(
        "checkpoint-1000/snapshot-ready.json"
    )
    stability.emit_scans(result, root / "stability/analysis/scans")
    exported = json.loads((root / "stability/analysis/scans/RESULTS.json").read_text())
    assert exported["training"][run]["status"] == "completed"
    assert not (final / "trainer_state.json").exists()
    assert (final / "adapter_model.safetensors").read_bytes() == b"weights-never-loaded"


def test_scan_weights_only_final_cannot_borrow_earlier_step_state(experiment):
    root, _, _ = experiment
    scan_setup(root)
    run = stability.SCAN_RUNS[0]
    scan_training(root, run, complete=True)
    native = root / "stability" / run / "checkpoint-1000"
    final = native.parent / "final"
    final.mkdir()
    (final / "snapshot-ready.json").write_bytes(
        (native / "snapshot-ready.json").read_bytes()
    )
    (native / "trainer_state.json").unlink()
    with pytest.raises(ValueError, match="同step.*trainer_state"):
        stability.scan_native(root.resolve(), run)


def test_scan_state_conflict_still_fails_with_final_alias(experiment):
    root, _, _ = experiment
    scan_setup(root)
    run = stability.SCAN_RUNS[0]
    scan_training(root, run, complete=True)
    native = root / "stability" / run / "checkpoint-1000"
    final = native.parent / "final"
    final.mkdir()
    (final / "snapshot-ready.json").write_bytes(
        (native / "snapshot-ready.json").read_bytes()
    )
    state = json.loads((native / "trainer_state.json").read_text())
    state["log_history"][0]["loss"] = 99.0
    put(final / "trainer_state.json", state)
    with pytest.raises(ValueError, match="训练日志冲突"):
        stability.scan_native(root.resolve(), run)


def test_scan_repeated_zero_episodes_and_unscheduled_gaps_are_not_permanence():
    points = [
        {"step": step, "strict": strict, "loose": 800, "total": 2000, "protocol": {}}
        for step, strict in [(500, 0), (1500, 10), (2000, 0)]
    ]
    score = stability.scan_score_summary(points, 2000, 2000)
    assert score["adjacent_observed"][0]["skipped_scheduled_points"] == 1
    assert score["first_strict_zero_step"] == 500
    assert score["first_positive_after_zero_step"] == 1500
    assert score["first_strict_zero_at_terminal_observation_with_no_followup"] is False
    assert score["latest_evaluated_is_strict_zero"] is True
    assert score["final_checkpoint_is_strict_zero"] is True
    assert len(score["strict_zero_episodes"]) == 2
    assert score["strict_zero_episodes"][0]["last_previous_eval_step"] is None
    assert score["strict_zero_episodes"][1]["recovery_step"] is None
    assert score["raw_point_trends"]["loose"]["strictly_monotone"] is False
    assert score["raw_point_trends"]["loose"]["nondecreasing"] is True
