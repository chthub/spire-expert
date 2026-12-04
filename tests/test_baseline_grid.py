"""grid仅使用本地替身；禁止真实API、整局及真实进程池。"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import baseline_grid as grid
from sim.env import EXCLUDED_EVENT_IDS


def terminal(seed, *, won=False, error=False):
    role = {"status": "error" if error else "victory" if won else "death",
            "over": not error, "won": won, "transport_errors": 0}
    if error:
        role.update(error_type="RecordedFailure", error_trace="original safe stack")
    return {"seed": seed, "model": dict(role), "teacher": dict(role)}


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def protocol():
    return grid.read_json(grid.PROTOCOL_DIR / "Silent_A5.json")


@pytest.fixture
def fake_runs(monkeypatch):
    calls = []
    monkeypatch.setattr(grid, "check_fixture", lambda p: {"phase": "event", "advanced_game": False})

    def run(task):
        seed, protocol, config = task
        calls.append((seed, copy.deepcopy(config), protocol["character"]))
        path = Path(config["output"]) / f"seed-{seed:02d}"
        path.mkdir()
        (path / "model.jsonl").write_text("MODEL ORIGINAL\n")
        (path / "teacher.jsonl").write_text("TEACHER ORIGINAL\n")
        pair = terminal(seed)
        pair["endpoint"] = config["endpoint"]
        put(path / "summary.json", pair)
        return pair

    monkeypatch.setattr(grid.baseline, "run_pair", run)
    monkeypatch.setattr(grid.baseline, "parallel_pairs", lambda tasks, workers: [run(task) for task in tasks])
    return calls


@pytest.fixture
def config():
    return {"mode": "api", "model": grid.MODEL, "key": "TEST_SECRET"}


def test_fifteen_immutable_protocols_are_direct_baseline_inputs_and_sha_verified():
    paths = list(grid.PROTOCOL_DIR.glob("*.json"))
    assert len(paths) == 15 and {path.stem for path in paths} == set(grid.CELLS)
    for path in paths:
        protocol = grid.read_json(path)
        grid.validate_protocol(protocol, path.stem)
        assert "brief" not in path.read_text()
        assert protocol["workers"] == 20 and tuple(protocol["base_urls"]) == grid.ENDPOINTS
        assert protocol["model"]["trained"] is False and protocol["neow_start"] is True
        assert protocol["game"]["sims"] == 1000 and protocol["game"]["boss_sims"] == 4000
        assert protocol["metadata"]["event_exclusions"]["ids"] == list(EXCLUDED_EVENT_IDS)
        assert grid.baseline.effective_game(protocol)["input_mode"] == "independent"
        teacher = grid.registered_teacher(protocol)
        with (grid.REPO / teacher["model_path"]).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == teacher["sha256"]
        if path.stem != "Ironclad_A0":
            assert "teacher_metadata" in protocol


def test_champion_sha_mismatch_is_rejected(tmp_path, monkeypatch):
    weights = tmp_path / "weights.onnx"
    weights.write_bytes(b"NOT A MODEL")
    monkeypatch.setattr(grid, "teacher_champion_config", lambda _: {"model_path": str(weights), "sha256": "wrong"})
    with pytest.raises(ValueError, match="SHA"):
        grid.champion_metadata("Silent")


@pytest.mark.parametrize("change", [
    {"workers": 21}, {"base_urls": ["http://127.0.0.1:18113/v1"]}, {"decision_mode": "parity"},
    {"neow_start": False}, {"model": {"trained": True, "repository": "other"}},
])
def test_disallowed_configuration_never_starts_workers(protocol, change):
    protocol.update(change)
    with pytest.raises(ValueError):
        grid.validate_protocol(protocol, "Silent_A5", verify_weights=False)


def test_preflight_is_serial_then_only_one_twenty_worker_pool(tmp_path, protocol, config, fake_runs, monkeypatch):
    pools = []
    serial = grid.baseline.run_pair

    def parallel(tasks, workers):
        assert [seed for seed, _, _ in fake_runs] == [0]
        pools.append(workers)
        return [serial(task) for task in tasks]

    monkeypatch.setattr(grid.baseline, "parallel_pairs", parallel)
    result = grid.run_cell(tmp_path, "Silent_A5", protocol, config)
    assert pools == [20] and result["complete"]
    assert [seed for seed, _, _ in fake_runs] == list(range(20))
    assert [config["endpoint"] for _, config, _ in fake_runs] == [grid.ENDPOINTS[i % 4] for i in range(20)]
    assert all("attempt-01" in config["output"] for _, config, _ in fake_runs)
    assert all(config["key"] == "TEST_SECRET" for _, config, _ in fake_runs)
    progress = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert progress[0]["event"] == "cell_start" and progress[-1]["event"] == "cell_end"
    assert sum(row["event"] == "seed_complete" for row in progress) == 20
    assert "TEST_SECRET" not in (tmp_path / "progress.jsonl").read_text()
    saved = grid.read_json(tmp_path / "Silent_A5/attempt-01/summary.json")
    assert saved["preflight_ok"] and saved["started_at"] and saved["ended_at"]
    assert saved["sessions"][0]["seeds"] == list(range(20))


def test_failed_preflight_stops_rest_without_hiding_failure(tmp_path, protocol, config, monkeypatch):
    monkeypatch.setattr(grid, "check_fixture", lambda _: {})
    monkeypatch.setattr(grid.baseline, "run_pair", lambda _: terminal(0, error=True))
    monkeypatch.setattr(grid.baseline, "parallel_pairs", lambda *a: pytest.fail("preflight失败后启动了池"))
    result = grid.run_cell(tmp_path, "Silent_A5", protocol, config)
    assert result["failed_seeds"] == [0] and result["missing_seeds"] == list(range(1, 20))
    assert result["runs"][0]["model"]["error_trace"] == "original safe stack"
    attempt = grid.read_json(tmp_path / "Silent_A5/attempt-01/summary.json")
    assert not attempt["preflight_ok"] and attempt["skipped_seeds"] == list(range(1, 20))


def test_resume_reads_summaries_without_changing_original_logs(tmp_path, protocol, config, fake_runs):
    grid.run_cell(tmp_path, "Silent_A5", protocol, config, seeds=[0, 1])
    path = tmp_path / "Silent_A5/attempt-01/seed-00/model.jsonl"
    before = path.read_bytes()
    calls = len(fake_runs)
    with pytest.raises(FileExistsError):
        grid.run_cell(tmp_path, "Silent_A5", protocol, config, seeds=[0, 1])
    grid.run_cell(tmp_path, "Silent_A5", protocol, config, seeds=[0, 1], resume=True)
    assert len(fake_runs) == calls and path.read_bytes() == before
    assert len(grid.read_json(tmp_path / "Silent_A5/attempt-01/summary.json")["sessions"]) == 2


def test_resume_partial_attempt_keeps_failed_seed_and_runs_only_unvisited(tmp_path, protocol, config, fake_runs):
    directory = tmp_path / "Silent_A5/attempt-01"
    put(directory / "protocol.json", {"protocol": protocol, "requested_seeds": [0, 1, 2, 3]})
    put(directory / "seed-00/summary.json", terminal(0))
    put(directory / "seed-01/summary.json", terminal(1, error=True))
    result = grid.run_cell(tmp_path, "Silent_A5", protocol, config, resume=True)
    assert [seed for seed, _, _ in fake_runs] == [2, 3]
    assert result["failed_seeds"] == [1]
    assert result["runs"][1]["model"]["error_type"] == "RecordedFailure"


def test_orphan_seed_directory_is_not_overwritten_or_automatically_retried(tmp_path, protocol, config, fake_runs):
    directory = tmp_path / "Silent_A5/attempt-01"
    put(directory / "protocol.json", {"protocol": protocol, "requested_seeds": [0]})
    put(directory / "seed-00/model.jsonl", {"unfinished": True})
    old = (directory / "seed-00/model.jsonl").read_bytes()
    result = grid.run_cell(tmp_path, "Silent_A5", protocol, config, resume=True)
    assert not fake_runs and result["failed_seeds"] == [0]
    assert (directory / "seed-00/model.jsonl").read_bytes() == old


def test_retry_attempt_selects_latest_valid_keeps_healthy_and_all_failures(tmp_path, protocol, config, fake_runs):
    cell = tmp_path / "Silent_A5"
    for seed in range(20):
        put(cell / f"attempt-01/seed-{seed:02d}/summary.json", terminal(seed, error=seed == 3))
    healthy = (cell / "attempt-01/seed-00/summary.json").read_bytes()
    result = grid.run_cell(tmp_path, "Silent_A5", protocol, config, attempt=2, seeds=[3])
    assert result["complete"]
    assert [seed for seed, _, _ in fake_runs] == [3]
    selected = {row["seed"]: row for row in result["selected_results"]}
    assert selected[3]["attempt"] == "attempt-02" and selected[0]["attempt"] == "attempt-01"
    assert (cell / "attempt-01/seed-00/summary.json").read_bytes() == healthy
    assert len(result["attempt_results"]) == 21
    put(cell / "attempt-03/seed-00/summary.json", terminal(0, error=True))
    result = grid.scan_cell(tmp_path, "Silent_A5", protocol, [])
    assert result["complete"] and result["selected_results"][0]["attempt"] == "attempt-01"
    assert result["attempt_results"][-1]["pair"]["model"]["error_trace"] == "original safe stack"


def test_fixes_invalidate_only_explicit_attempt_and_seed_before_selection(tmp_path, protocol):
    for attempt in (1, 2):
        for seed in (0, 1):
            put(tmp_path / f"Silent_A5/attempt-{attempt:02d}/seed-{seed:02d}/summary.json", terminal(seed))
    fixes = [{"id": "fix-a", "description": "仅seed0", "affected_cells": ["Silent_A5"],
              "affected_seeds": [0], "invalidated_attempts": ["attempt-02"]}]
    result = grid.scan_cell(tmp_path, "Silent_A5", protocol, fixes)
    selected = {row["seed"]: row for row in result["selected_results"]}
    assert selected[0]["attempt"] == "attempt-01" and selected[1]["attempt"] == "attempt-02"
    assert result["attempt_results"][2]["invalidated_by"] == ["fix-a"]
    fixes[0]["invalidated_attempts"] = ["attempt-02", "attempt-01"]
    assert grid.scan_cell(tmp_path, "Silent_A5", protocol, fixes)["invalidated_seeds"] == [0]


def test_active_wall_accumulates_sessions_not_utc_downtime(tmp_path, protocol, config, fake_runs, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(grid.time, "monotonic", lambda: clock[0])
    serial = grid.baseline.run_pair

    def timed(task):
        clock[0] += 4
        return serial(task)

    monkeypatch.setattr(grid.baseline, "run_pair", timed)
    grid.run_cell(tmp_path, "Silent_A5", protocol, config, seeds=[0])
    clock[0] += 90000  # 停机空档绝不计入累计active秒。
    grid.run_cell(tmp_path, "Silent_A5", protocol, config, seeds=[0], resume=True)
    result = grid.scan_cell(tmp_path, "Silent_A5", protocol, [])
    assert result["wall_seconds"] == 4 and len(result["sessions"]) == 2


def test_fixture_failure_and_keyboard_interrupt_write_safe_stack_and_final_session(tmp_path, protocol, config, monkeypatch):
    def fail(_):
        raise RuntimeError("fixture TEST_SECRET broke")

    monkeypatch.setattr(grid, "check_fixture", fail)
    result = grid.run_cell(tmp_path, "Silent_A5", protocol, config, seeds=[0])
    assert result["runner_errors"][0]["error_type"] == "RuntimeError"
    assert "TEST_SECRET" not in result["runner_errors"][0]["error_trace"]
    assert result["sessions"][0]["ended_at"]
    monkeypatch.setattr(grid, "check_fixture", lambda _: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        grid.run_cell(tmp_path, "Silent_A5", protocol, config, attempt=2, seeds=[0])
    assert grid.read_json(tmp_path / "Silent_A5/attempt-02/summary.json")["sessions"][0]["ended_at"]


def test_main_skips_main_ironclad_completed_attempt_and_runs_cells_sequentially(tmp_path, monkeypatch):
    monkeypatch.setattr(grid, "CELLS", ("Ironclad_A0", "Silent_A5", "Defect_A10"))
    monkeypatch.setenv("OPENAI_API_KEY", "TEST_SECRET")
    monkeypatch.setattr(grid, "validate_protocol", lambda *a, **kw: None)
    for seed in range(20):
        put(tmp_path / f"Ironclad_A0/attempt-01/seed-{seed:02d}/summary.json", terminal(seed))
    put(tmp_path / "Ironclad_A0/attempt-01/summary.json", {
        "started_at": "2026-11-16T00:00:00+00:00", "ended_at": "2026-11-16T00:00:10+00:00",
        "wall_seconds": 10, "requested_seeds": list(range(20)), "runs": [terminal(i) for i in range(20)],
    })
    calls = []

    def run(root, cell, protocol, config, **kwargs):
        calls.append(cell)
        for seed in range(20):
            put(root / f"{cell}/attempt-01/seed-{seed:02d}/summary.json", terminal(seed))
        return grid.scan_cell(root, cell, protocol, [])

    monkeypatch.setattr(grid, "run_cell", run)
    assert grid.main(["--output-root", str(tmp_path), "--skip-completed", "--resume"]) == 0
    assert calls == ["Silent_A5", "Defect_A10"]
    metadata = grid.read_json(tmp_path / "metadata.json")
    assert "Ironclad_A0" in metadata["teacher_metadata"]
    assert grid.read_json(tmp_path / "summary.json")["cells"][0]["wall_seconds"] == 10


def test_check_fixture_performs_only_readonly_champion_front_pass(protocol, monkeypatch):
    reads = []
    rm = SimpleNamespace(rng_counters=lambda: {"x": 0})
    env = SimpleNamespace(rm=rm, character="Silent", ascension=5, mode="agent", phase="event", floor=0,
                          in_combat=False, legal_actions=lambda: [{"action": "event_choice", "idx": 0}])
    monkeypatch.setattr(grid, "SpireEnv", lambda: SimpleNamespace(reset=lambda *a, **kw: env))

    def evaluate(value):
        reads.append(value)
        return [{"action": "event_choice", "idx": 0}], [1.0], 0.0, 0

    monkeypatch.setattr(grid, "Teacher", lambda **kw: SimpleNamespace(agent=SimpleNamespace(evaluate_with_actions=evaluate)))
    assert grid.check_fixture(protocol)["advanced_game"] is False and reads == [rm]


@pytest.mark.parametrize("text,expected", [(None, [0, 1, 2]), ("0-2", [0, 1, 2]), ("2,0", [2, 0])])
def test_seed_parser(text, expected):
    assert grid.parse_seeds(text, [0, 1, 2]) == expected


@pytest.mark.parametrize("text", ["0,0", "4", "2-0", ""])
def test_invalid_seed_parser(text):
    with pytest.raises(ValueError):
        grid.parse_seeds(text, [0, 1, 2])
