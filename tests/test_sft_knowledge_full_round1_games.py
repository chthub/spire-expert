"""只读历史资料与mock运行；测试不建真实游戏、不调用模型或GPU。"""

import builtins
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from train.sft.knowledge import full_round1_games as games


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    return games.prepare(tmp_path_factory.mktemp("round1-preparation"))


def test_prepare_has_no_runtime_imports_or_requests(monkeypatch, tmp_path):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {
            "sim",
            "eval",
            "httpx",
            "requests",
            "torch",
            "sts2_rs",
        }:
            raise AssertionError(f"prepare不应导入运行模块: {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    prepared = games.prepare(tmp_path)
    assert prepared["planned_model_games"] == 40
    assert prepared["new_teacher_games"] == prepared["new_api_requests"] == 0
    assert prepared["stage"] == "prepared_not_started"
    assert all(
        row["baseline"] == row["current"] for row in prepared["source_checks"].values()
    )


def test_actual_baseline_pairs_and_protocols(plan):
    a0, a5 = plan["cells"]
    assert (a0["baseline_model"]["victory"], a5["baseline_model"]["victory"]) == (0, 0)
    assert (
        a0["baseline_model"]["mean_floor_valid_terminal"],
        a5["baseline_model"]["mean_floor_valid_terminal"],
    ) == (22.0, 17.95)
    assert a5["baseline_model"]["mean_floor_display_1dp"] == "18.0"
    assert (a0["reused_teacher"]["victory"], a5["reused_teacher"]["victory"]) == (
        19,
        20,
    )
    for cell in plan["cells"]:
        assert [pair["seed"] for pair in cell["pairs"]] == list(range(20))
        assert (
            cell["baseline_model"]["engineering_failure"]
            == cell["reused_teacher"]["engineering_failure"]
            == 0
        )
        assert cell["comparison_projection"] == games.projection(
            games.load(Path(cell["reference_summary"]))["protocol"]
        )
        assert all(
            pair["baseline_model_log_audit"]["start_matches_protocol"]
            for pair in cell["pairs"]
        )
        assert all(
            pair["baseline_model_log_audit"]["requests_with_messages_and_state"] > 0
            for pair in cell["pairs"]
        )
        assert all(
            games.sha(Path(pair["teacher_source"]["summary_path"]))
            == pair["teacher_source"]["summary_sha256"]
            for pair in cell["pairs"]
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("decision_mode", "parity"),
        ("teacher_decision_mode", "parity"),
        ("search", "clairvoyant"),
        ("combat_teacher_seed", 1),
        ("neow_start", False),
        ("seeds", [0]),
        ("game_version", "v0.107.1"),
    ],
)
def test_protocol_rejects_drift(plan, field, value):
    protocol = copy.deepcopy(plan["cells"][0]["protocol"])
    protocol[field] = value
    with pytest.raises(ValueError):
        games.verify_protocol(protocol, 0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("map_layout", "brief"),
        ("max_requests", 999),
        ("max_output_tokens", 1024),
        ("sims", 999),
        ("boss_sims", 1000),
        ("context_budget_tokens", 32768),
        ("auto_single_action", False),
    ],
)
def test_budget_and_layout_are_frozen(plan, field, value):
    protocol = copy.deepcopy(plan["cells"][0]["protocol"])
    protocol["game"][field] = value
    with pytest.raises(ValueError):
        games.verify_protocol(protocol, 0)


def mock_rows(plan):
    path = Path(plan["cells"][0]["pairs"][0]["baseline_model_log_audit"]["path"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    start = next(row for row in rows if row["类型"] == "开始")
    request = next(row for row in rows if row["类型"] == "模型输出")
    result = {
        "status": "death",
        "floor": 10,
        "won": False,
        "over": True,
        "steps": 2,
        "requests": 1,
        "elapsed_seconds": 1.0,
        "transport_errors": 0,
    }
    return [start, request, {"类型": "结束", **result}], result


@pytest.mark.parametrize("field", ["messages", "公开局面"])
def test_missing_real_messages_or_state_is_failure(plan, tmp_path, field):
    rows, _ = mock_rows(plan)
    del rows[1][field]
    path = tmp_path / "model.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    with pytest.raises(ValueError):
        games.audit_log(path, plan["cells"][0]["protocol"])


def test_win_death_engineering_pending_and_missing_usage():
    good = {
        "status": "victory",
        "over": True,
        "won": True,
        "floor": 45,
        "transport_errors": 0,
    }
    bad = {
        "status": "death",
        "over": True,
        "won": False,
        "floor": 12,
        "transport_errors": 1,
    }
    summary = games.describe([good, bad], expected=20)
    assert (
        summary["victory"],
        summary["death"],
        summary["engineering_failure"],
        summary["pending"],
    ) == (1, 0, 1, 18)
    assert summary["mean_floor_valid_terminal"] == 45
    assert summary["mean_floor_denominator"] == 1
    assert summary["input_tokens"] is None
    assert summary["server_reasoning_tokens"] is None
    json.dumps(summary, allow_nan=False)
    assert games.describe([])["mean_floor_valid_terminal"] is None


@pytest.mark.parametrize(
    "b,c,p",
    [(0, 0, 1.0), (1, 0, 1.0), (8, 0, 0.0078125), (0, 8, 0.0078125), (2, 2, 1.0)],
)
def test_exact_mcnemar(b, c, p):
    assert games.mcnemar_exact(b, c) == p


def test_runtime_uses_existing_api_and_never_runs_teacher(plan, monkeypatch, tmp_path):
    import eval.llm_client as client_module
    import eval.run_game as game_module
    import sim.env as env_module

    calls = []
    rows, result = mock_rows(plan)

    class FakeEnv:
        floor = 10

        def reset(self, *args, **kwargs):
            calls.append(("reset", args, kwargs))
            return self

    class FakeClient:
        def __init__(self, **kwargs):
            calls.append(("client", kwargs))

        def close(self):
            calls.append(("close",))

    def fake_play(env, client, stream, **kwargs):
        calls.append(("run_game", kwargs))
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return copy.deepcopy(result)

    def forbidden(*args, **kwargs):
        raise AssertionError("测试禁止真实Teacher或CombatTeacher")

    monkeypatch.setattr(env_module, "SpireEnv", FakeEnv)
    monkeypatch.setattr(env_module, "Teacher", forbidden)
    monkeypatch.setattr(env_module, "CombatTeacher", forbidden)
    monkeypatch.setattr(client_module, "OpenAIClient", FakeClient)
    monkeypatch.setattr(game_module, "run_game", fake_play)
    key = tmp_path / "key"
    key.write_text("test-only-secret")
    cell = plan["cells"][0]
    task: dict[str, Any] = {
        "seed": 0,
        "cell": cell["cell"],
        "attempt": 1,
        "directory": str(tmp_path / "fake-game"),
        "protocol": cell["protocol"],
        "reference": cell["pairs"][0],
        "model": "mock-model",
        "endpoint": "http://127.0.0.1:9999/v1",
        "key_file": str(key),
    }
    pair = games.play_model(task)
    assert pair["new_teacher_games"] == 0
    assert pair["teacher"] == task["reference"]["teacher"]
    assert pair["base_model"] == task["reference"]["base_model"]
    assert pair["model"]["status"] == "death"
    assert pair["log_contract"]["requests_with_messages_and_state"] == 1
    assert calls[0][1] == (0, "Ironclad", 0, "v0.111.0")
    assert calls[0][2]["mode"] == "agent" and calls[0][2]["neow_start"] is True
    assert (
        calls[0][2]["excluded_events"]
        == cell["protocol"]["metadata"]["event_exclusions"]["ids"]
    )
    assert calls[1][1] == {
        "base_url": task["endpoint"],
        "model": "mock-model",
        "api_key": "test-only-secret",
        "timeout": 300,
        "max_tokens": 512,
    }
    assert calls[2][1] == {"endpoint": task["endpoint"], **games.GAME}
    assert "test-only-secret" not in json.dumps(pair)
    assert calls[-1] == ("close",)


def test_run_requires_explicit_endpoint_model_before_preparation(tmp_path):
    with pytest.raises(ValueError):
        games.execute(tmp_path, [], "", None)
    assert not (tmp_path / "preparation.json").exists()


def fake_deployment(tmp_path, run="new_stability_r16_not_an_old_run"):
    model_dir = tmp_path / "stability" / "merged" / run
    adapter = tmp_path / "stability" / run / "final"
    model_dir.mkdir(parents=True)
    adapter.mkdir(parents=True)
    (model_dir / "model.safetensors").write_bytes(b"synthetic CPU-only merged bytes")
    (adapter / "adapter_model.safetensors").write_bytes(
        b"synthetic CPU-only adapter bytes"
    )
    games.save(
        model_dir / "generation_config.json",
        {"temperature": 0.7, "top_k": 20, "top_p": 0.8},
    )
    games.save(adapter / "adapter_config.json", {"r": 16})

    def files(directory):
        return [
            {
                "file": str(path.relative_to(directory)),
                "bytes": path.stat().st_size,
                "sha256": games.sha(path),
            }
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        ]

    weights = files(model_dir)
    games.save(
        model_dir.with_name(model_dir.name + ".merge.json"),
        {
            "source_checkpoint": str(adapter),
            "output": str(model_dir),
            "adapter_files": files(adapter),
            "merged_files": weights,
        },
    )
    evidence = tmp_path / "deployment-evidence.json"
    games.save(
        evidence,
        {
            "verified_effective_sampling": {
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.8,
            },
            "generation_config_mode": "auto",
            "served_model": "mock-model",
            "base_url": "http://127.0.0.1:9999/v1",
            "source_checkpoint": str(model_dir),
            "model_dir": str(model_dir),
            "weight_files": weights,
            "manifest_sha256": "a" * 64,
            "launch": {"manifest_sha256": "a" * 64, "files": weights},
        },
    )
    return evidence


def test_mock_40_jobs_and_retry_only_failed_seed(plan, monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(games, "prepare", lambda output: plan)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "99")
    key = tmp_path / "key"
    key.write_text("test-only-secret")
    sampling = fake_deployment(tmp_path)

    def fake_play(task):
        called.append((task["cell"], task["seed"], task["attempt"]))
        failed = (
            task["cell"] == "Ironclad_A0" and task["seed"] == 1 and task["attempt"] == 1
        )
        pair = {
            "seed": task["seed"],
            "cell": task["cell"],
            "attempt": task["attempt"],
            "server_model": task["model"],
            "model": {
                "status": "error" if failed else "death",
                "over": not failed,
                "won": False,
                "floor": 12,
                "transport_errors": 0,
            },
            "teacher": task["reference"]["teacher"],
            "base_model": task["reference"]["base_model"],
            "new_teacher_games": 0,
        }
        games.save(Path(task["directory"]) / "summary.json", pair)
        return pair

    monkeypatch.setattr(games, "play_model", fake_play)
    first = games.execute(
        tmp_path,
        ["http://127.0.0.1:9999/v1"],
        "mock-model",
        key,
        workers=1,
        deployment_evidence=sampling,
    )
    assert len(called) == 40
    assert first["complete"] is False
    assert first["engineering_failed_attempts"] == 1
    assert first["cells"][0]["paired_with_teacher"]["denominator"] == 19
    second = games.execute(
        tmp_path,
        ["http://127.0.0.1:9999/v1"],
        "mock-model",
        key,
        workers=1,
        attempt=2,
        deployment_evidence=sampling,
    )
    assert len(called) == 41
    assert called[-1] == ("Ironclad_A0", 1, 2)
    assert second["complete"] is True
    assert second["engineering_failed_attempts"] == 1
    assert all(
        cell["model"]["normal_terminal_denominator"] == 20 for cell in second["cells"]
    )
    assert second["all_model_attempts"] == 41
    assert second["new_teacher_games"] == 0
    assert first["cells"][0]["selected_pairs"][1]["model"]["status"] == "error"


def test_bad_sampling_evidence_prevents_run(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-secret")
    evidence = tmp_path / "sampling.json"
    games.save(evidence, {"temperature": 0.0, "top_k": 20, "top_p": 0.8})
    with pytest.raises(ValueError, match="采样值与基线不符"):
        games.execute(
            tmp_path,
            ["http://127.0.0.1:9999/v1"],
            "mock-model",
            None,
            deployment_evidence=evidence,
        )
    assert not (tmp_path / "preparation.json").exists()


def test_stability_default_and_fresh_run_merge_evidence(tmp_path):
    evidence = fake_deployment(tmp_path, "fresh_future_run_任意名字")
    binding = games.deployment_binding(
        [evidence], ["http://127.0.0.1:9999/v1"], "mock-model"
    )
    deployment = binding["deployments"][0]
    assert games.OUTPUT.as_posix().endswith("/stability/games")
    assert binding["verification"] == "local_files_only_no_requests"
    assert binding["sampling"] == {"temperature": 0.7, "top_k": 20, "top_p": 0.8}
    assert deployment["local_weight_sha_checked"] is True
    assert Path(deployment["model_dir"]).parent.name == "merged"
    assert Path(deployment["source_adapter"]).name == "final"
    assert Path(deployment["source_adapter"]).parent.name == "fresh_future_run_任意名字"
    assert deployment["evidence_sha256"] == games.sha(evidence)


@pytest.mark.parametrize(
    "field,value",
    [
        ("served_model", "wrong-model"),
        ("base_url", "http://127.0.0.1:1234/v1"),
        ("generation_config_mode", "vllm"),
    ],
)
def test_deployment_binds_explicit_endpoint_alias_and_game_defaults(
    tmp_path, field, value
):
    path = fake_deployment(tmp_path)
    evidence = games.load(path)
    evidence[field] = value
    games.save(path, evidence)
    with pytest.raises(ValueError):
        games.deployment_binding([path], ["http://127.0.0.1:9999/v1"], "mock-model")


@pytest.mark.parametrize(
    "changed",
    ["merged", "adapter", "merge_output", "missing_merge", "launch", "unlisted_weight"],
)
def test_exact_weights_and_merge_source_cannot_drift(tmp_path, changed):
    path = fake_deployment(tmp_path)
    evidence = games.load(path)
    model_dir = Path(evidence["model_dir"])
    merge_path = model_dir.with_name(model_dir.name + ".merge.json")
    merge = games.load(merge_path)
    if changed == "merged":
        target = model_dir / "model.safetensors"
        target.write_bytes(b"x" * target.stat().st_size)
    elif changed == "adapter":
        target = Path(merge["source_checkpoint"]) / "adapter_model.safetensors"
        target.write_bytes(b"x" * target.stat().st_size)
    elif changed == "merge_output":
        merge["output"] = str(tmp_path / "other-run")
        games.save(merge_path, merge)
    elif changed == "missing_merge":
        merge_path.unlink()
    elif changed == "unlisted_weight":
        (model_dir / "unlisted.safetensors").write_bytes(b"not manifested")
    else:
        evidence["launch"]["manifest_sha256"] = "b" * 64
        games.save(path, evidence)
    with pytest.raises(ValueError):
        games.deployment_binding([path], ["http://127.0.0.1:9999/v1"], "mock-model")


def test_sampling_only_and_missing_evidence_cannot_start_game(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-secret")
    sampling = tmp_path / "bare-sampling.json"
    games.save(sampling, {"temperature": 0.7, "top_k": 20, "top_p": 0.8})
    for evidence in (None, sampling):
        with pytest.raises(ValueError):
            games.execute(
                tmp_path,
                ["http://127.0.0.1:9999/v1"],
                "mock-model",
                None,
                deployment_evidence=evidence,
            )
    assert not (tmp_path / "preparation.json").exists()


def test_multiple_endpoints_need_one_evidence_each_for_identical_weights(tmp_path):
    path = fake_deployment(tmp_path)
    other = tmp_path / "other-deployment.json"
    evidence = games.load(path)
    evidence["base_url"] = "http://127.0.0.1:9998/v1"
    games.save(other, evidence)
    urls = ["http://127.0.0.1:9999/v1", "http://127.0.0.1:9998/v1"]
    assert (
        len(games.deployment_binding([path, other], urls, "mock-model")["deployments"])
        == 2
    )
    with pytest.raises(ValueError):
        games.deployment_binding([path], urls, "mock-model")
