"""基线报告只读摘要：最终attempt、精确作废、缺失usage与真实wall。"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from eval.baseline_report import (
    ASCENSIONS,
    CHARACTERS,
    build_report,
    exact_mcnemar,
    main,
    render_markdown,
)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def run(won=False, **changes):
    return {"status": "victory" if won else "death", "over": True, "won": won, "floor": 45 if won else 23,
            "elapsed_seconds": 10, "requests": 4, "input_tokens": 120, "output_tokens": 30,
            "server_reasoning_tokens": 20, "usage_reported_calls": 4, "usage_missing_calls": 0,
            "transport_errors": 0, "invalid_outputs": 0, "repair_attempts": 0, "repaired_decisions": 0,
            "fallbacks": 0, "started_at": "2026-11-16T00:00:00Z", "ended_at": "2026-11-16T00:00:10Z", **changes}


def pair(root, seed, model=None, teacher=None, attempt=1, cell="Ironclad_A0"):
    path = root / cell / f"attempt-{attempt:02d}" / f"seed-{seed:02d}" / "summary.json"
    payload = {"seed": seed}
    if model is not None:
        payload["model"] = model
    if teacher is not None:
        payload["teacher"] = teacher
    save(path, payload)
    return path


def cell(report, name="Ironclad_A0"):
    return next(row for row in report["cells"] if row["cell"] == name)


def test_empty_root_has_fifteen_pending_cells_not_fake_scores(tmp_path):
    report = build_report(tmp_path / "not-yet-created")
    assert report["planned_pairs"] == 300 and len(report["cells"]) == 15
    assert report["completed_pairs"] == 0
    assert all(row["state"] == "pending" for row in report["cells"])
    assert all(row["model"]["wins"] is None for row in report["cells"])
    text = render_markdown(report)
    assert "pending" in text
    assert "nan" not in text.lower() and "inf" not in text.lower()
    assert "0.00" not in text
    assert not (tmp_path / "not-yet-created").exists()


def test_death_is_valid_failure_is_separate_and_floor_denominator_is_explicit(tmp_path):
    pair(tmp_path, 0, run(), run(True))
    pair(tmp_path, 1, run(True), run(floor=None))
    pair(tmp_path, 2, run(status="error", over=False, won=False), run())
    stats = cell(build_report(tmp_path))
    assert stats["completed_pairs"] == 3
    assert stats["model"]["wins"] == 1 and stats["model"]["valid_runs"] == 2
    assert stats["model"]["final_failed_runs"] == 1
    assert stats["model"]["floors"] == {"recorded_games": 2, "denominator_games": 2, "total": 68, "mean": 34, "median": 34}
    assert stats["teacher"]["valid_runs"] == 3 and stats["teacher"]["floors"]["recorded_games"] == 2
    text = render_markdown(build_report(tmp_path))
    assert "1/2" in text and "2/3局有层数" in text


@pytest.mark.parametrize("failed", [run(status="max_requests", over=False), run(transport_errors=1), run(over=False)])
def test_nonterminal_or_transport_failures_do_not_enter_win_denominator(tmp_path, failed):
    pair(tmp_path, 0, failed, run())
    stats = cell(build_report(tmp_path))
    assert stats["model"]["valid_runs"] == 0
    assert stats["model"]["final_failed_runs"] == 1
    assert stats["paired"]["exact_mcnemar_p"] is None


def test_latest_attempt_replaces_same_seed_but_preserves_other_seeds(tmp_path):
    pair(tmp_path, 0, run(status="error", over=False), run())
    pair(tmp_path, 1, run(), run(True))
    pair(tmp_path, 0, run(True), run(True), attempt=2)
    pair(tmp_path, 2, run(status="error", over=False), run(), attempt=2)
    stats = cell(build_report(tmp_path))
    model = stats["model"]
    assert model["observed_attempt_runs"] == 4 and model["final_observed_runs"] == 3
    assert model["raw_failed_attempts"] == 2 and model["first_attempt_failed_runs"] == 1
    assert model["superseded_failed_attempts"] == 1
    assert model["final_failed_runs"] == model["rerun_final_failed_runs"] == 1
    assert stats["model"]["valid_runs"] == 2
    assert [(row["seed"], row["attempt"]) for row in stats["selected"]["model"]] == [(0, 2), (1, 1), (2, 2)]


def test_exact_fix_invalidation_is_per_role_and_never_drops_entire_cell(tmp_path):
    path = pair(tmp_path, 0, run(True), run(True))
    pair(tmp_path, 1, run(), run())
    save(tmp_path / "fixes.json", [{"id": "fix-1", "description": "某模型执行问题",
                                    "affected_cells": ["Ironclad_A0"], "affected_seeds": [0],
                                    "invalidated_attempts": [{"relativepath": path.relative_to(tmp_path).as_posix(), "role": "model"}]}])
    stats = cell(build_report(tmp_path))
    assert stats["completed_pairs"] == 1
    assert stats["model"]["valid_runs"] == 1 and stats["teacher"]["valid_runs"] == 2
    assert stats["model"]["invalidated_attempt_runs"] == 1
    pair(tmp_path, 0, run(), attempt=2)
    stats = cell(build_report(tmp_path))
    assert stats["completed_pairs"] == 2
    assert stats["selected"]["teacher"][0]["attempt"] == 1
    assert stats["selected"]["model"][0]["attempt"] == 2


def test_string_invalidation_excludes_whole_pair_and_broken_json_stays_pending(tmp_path):
    path = pair(tmp_path, 0, run(), run())
    save(tmp_path / "fixes.json", [{"invalidated_attempts": [str(path.parent.relative_to(tmp_path))]}])
    broken = tmp_path / "Ironclad_A0/attempt-02/seed-00/summary.json"
    broken.parent.mkdir(parents=True)
    broken.write_text('{"seed":', encoding="utf-8")
    report = build_report(tmp_path)
    assert cell(report)["completed_pairs"] == 0
    assert all(cell(report)[role]["final_observed_runs"] == 0 for role in ("model", "teacher"))
    assert any("JSONDecodeError" in issue for issue in report["issues"])


def test_usage_missing_stays_missing_partial_is_not_full_per_game_and_reasoning_is_not_added(tmp_path):
    pair(tmp_path, 0, run(input_tokens=None, output_tokens=None, usage_reported_calls=0, usage_missing_calls=4), run())
    pair(tmp_path, 1, run(input_tokens=80, output_tokens=20, usage_reported_calls=2, usage_missing_calls=2), run())
    pair(tmp_path, 2, run(input_tokens=120, output_tokens=30), run())
    model = cell(build_report(tmp_path))["model"]
    assert model["input_tokens"]["reported_total"] == 200
    assert model["input_tokens"]["mean_complete_per_game"] == 120
    assert model["input_tokens"]["complete_games"] == 1
    assert model["input_tokens"]["missing_games"] == 1
    assert model["output_tokens"]["reported_total"] == 50
    assert model["output_tokens"]["mean_complete_per_game"] == 30
    assert model["requests"]["mean"] == 4
    text = render_markdown(build_report(tmp_path))
    assert "1/3局usage完整" in text and "reasoning属于output" in text


def test_zero_usage_is_real_but_unproven_coverage_is_not_assumed_complete(tmp_path):
    data = run(input_tokens=0, output_tokens=0)
    pair(tmp_path, 0, data, run())
    unknown = run()
    unknown.pop("usage_reported_calls")
    unknown.pop("usage_missing_calls")
    pair(tmp_path, 1, unknown, run())
    model = cell(build_report(tmp_path))["model"]
    assert model["input_tokens"]["complete_games"] == 1
    assert model["input_tokens"]["mean_complete_per_game"] == 0
    assert model["input_tokens"]["partial_or_unknown_coverage_games"] == 1


def test_wall_is_concurrent_active_wall_not_sum_single_game_elapsed(tmp_path):
    for seed in range(2):
        pair(tmp_path, seed, run(elapsed_seconds=100), run(elapsed_seconds=200))
    save(tmp_path / "Ironclad_A0/summary.json", {"wall_seconds": 20, "sessions": [{"wall_seconds": 20, "seeds": [0, 1]}]})
    timing = cell(build_report(tmp_path))["timing"]
    assert timing["paired_per_hour"] == 360
    assert timing["model_observed_attempts_per_hour"] == 720
    assert timing["model_observed_window_seconds"] == 10
    assert timing["active_wall_seconds"] != 600


def test_resume_wall_excludes_shutdown_gap_and_model_window_explicitly_includes_it(tmp_path):
    pair(tmp_path, 0, run(), run())
    pair(tmp_path, 1, run(started_at="2026-11-16T01:00:00Z", ended_at="2026-11-16T01:00:10Z"), run(), attempt=2)
    for attempt, start, end in ((1, "00:00:00", "00:00:20"), (2, "01:00:00", "01:00:20")):
        save(tmp_path / f"Ironclad_A0/attempt-{attempt:02d}/summary.json",
             {"sessions": [{"started_at": f"2026-11-16T{start}Z", "ended_at": f"2026-11-16T{end}Z", "wall_seconds": 20}]})
    timing = cell(build_report(tmp_path))["timing"]
    assert timing["active_wall_seconds"] == 40
    assert timing["paired_per_hour"] == 180
    assert timing["model_observed_window_seconds"] == 3610
    assert "停机空档" in render_markdown(build_report(tmp_path))


def test_missing_model_times_do_not_turn_elapsed_sum_into_observed_window(tmp_path):
    pair(tmp_path, 0, run(started_at=None, ended_at=None, elapsed_seconds=123), run())
    timing = cell(build_report(tmp_path))["timing"]
    assert timing["paired_per_hour"] is None
    assert timing["model_observed_attempts_per_hour"] is None
    assert timing["model_observed_window_seconds"] is None


def test_repaired_illegal_output_is_diagnostic_not_terminal_failure(tmp_path):
    pair(tmp_path, 0, run(invalid_outputs=2, repair_attempts=2, repaired_decisions=1, fallbacks=1), run())
    stats = cell(build_report(tmp_path))["model"]
    assert stats["valid_runs"] == 1 and stats["final_failed_runs"] == 0
    assert stats["diagnostics"]["invalid_outputs"]["total"] == 2
    assert stats["diagnostics"]["fallbacks"]["total"] == 1


def test_exact_mcnemar_and_paired_denominator(tmp_path):
    assert exact_mcnemar(0, 0) == 1
    assert exact_mcnemar(5, 0) == 0.0625
    assert exact_mcnemar(3, 3) == 1
    with pytest.raises(ValueError):
        exact_mcnemar(-1, 0)
    pair(tmp_path, 0, run(True), run())
    pair(tmp_path, 1, run(), run(True))
    pair(tmp_path, 2, run(status="error", over=False), run())
    paired = cell(build_report(tmp_path))["paired"]
    assert paired == {"denominator": 2, "model_only_wins": 1, "teacher_only_wins": 1, "exact_mcnemar_p": 1}


def test_champion_metadata_and_protocol_compatibility_and_preflight_sampling(tmp_path):
    teacher = {"model_path": "champion.onnx", "features": "card_mods,reward_upgrade", "sha256": "abc"}
    save(tmp_path / "Ironclad_A0/attempt-01/protocol.json", {"teacher_champion": teacher,
         "protocol": {"model": {"trained": False}, "search": "beliefdraw", "sampling": "server defaults", "game": {"sims": 1000}}})
    save(tmp_path / "preflight.json", {"teacher_metadata": {"Silent": teacher}, "sampling_evidence": {"temperature": "saved evidence"}})
    text = render_markdown(build_report(tmp_path))
    assert "champion.onnx" in text and "card_mods,reward_upgrade" in text
    assert "saved evidence" in text and "server defaults" in text
    assert "首批Ironclad_A0计在这300对中" in text
    assert "GPU5→18101" in text and "标准9事件排除" in text


def test_a10_double_boss_floor_is_retained_and_endpoint_difference_explained(tmp_path):
    pair(tmp_path, 0, run(floor=46), run(True, floor=46), cell="Ironclad_A10")
    report = build_report(tmp_path)
    stats = cell(report, "Ironclad_A10")
    assert stats["teacher"]["floors"]["median"] == 46
    text = render_markdown(report)
    assert "A10正常终点可到46层，A0/A5通关为45层" in text
    assert "46层表示已走到第二Boss" in text
    assert "不能单独归因于PPO战略" in text


def test_grid_root_cell_keyed_metadata_and_pending_protocols_are_not_lost(tmp_path):
    champion = {"model_path": "saved-champion.onnx", "features": "", "sha256": "verified"}
    save(tmp_path / "metadata.json", {"teacher_metadata": {"Silent_A5": champion},
         "protocols": {"Silent_A5": {"character": "Silent", "ascension": 5, "search": "beliefdraw"}},
         "event_exclusions": ["STANDARD_EVENT_1"]})
    report = build_report(tmp_path)
    assert cell(report, "Silent_A5")["state"] == "pending"
    text = render_markdown(report)
    assert "saved-champion.onnx" in text and "STANDARD_EVENT_1" in text
    assert "#protocols/Silent_A5" in text
    assert report["completed_pairs"] == 0


def test_generator_is_read_only_serializable_and_cli_only_writes_requested_output(tmp_path):
    pair(tmp_path, 0, run(), run())
    before = {str(path): path.read_bytes() for path in tmp_path.rglob("*.json")}
    report = build_report(tmp_path)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    clone = copy.deepcopy(report)
    assert render_markdown(report) == render_markdown(clone)
    destination = tmp_path / "draft.md"
    assert main(["--root", str(tmp_path), "--output", str(destination)]) == 0
    assert destination.exists()
    assert before == {str(path): path.read_bytes() for path in tmp_path.rglob("*.json")}


def test_aggregate_weights_per_game_cost_not_cell_means(tmp_path):
    pair(tmp_path, 0, run(input_tokens=120), run(True))
    for seed in range(3):
        pair(tmp_path, seed, run(input_tokens=80), run(), cell="Silent_A0")
    report = build_report(tmp_path)
    aggregate = report["aggregate"]
    assert aggregate["model"]["wins"] == 0 and aggregate["model"]["valid_runs"] == 4
    assert aggregate["teacher"]["wins"] == 1 and aggregate["teacher"]["valid_runs"] == 4
    assert aggregate["model"]["input_tokens"]["mean_complete_per_game"] == 90
    assert aggregate["model"]["input_tokens"]["reported_total"] == 360
    assert aggregate["rerun_pair_attempts"] == 0


def test_a10_death_histogram_and_second_boss_outcomes_are_exact(tmp_path):
    floors = [16] * 3 + [31] * 2 + [45] * 3 + [46] * 12
    for seed, floor in enumerate(floors):
        pair(tmp_path, seed, run(), run(seed >= 16, floor=floor), cell="Ironclad_A10")
    report = build_report(tmp_path)
    teacher = cell(report, "Ironclad_A10")["teacher"]
    assert teacher["floor_histograms"]["death"] == {"16": 3, "31": 2, "45": 3, "46": 8}
    assert teacher["second_boss"] == {"reached": 12, "denominator": 20, "wins": 4, "deaths": 8, "known_floor_games": 20}
    text = render_markdown(report)
    assert "16:3、31:2、45:3、46:8" in text
    assert "12/20（20局有层数） | 4/12 | 8/12" in text
    assert "五个A10格全部列出" in text


def test_completed_grid_leads_with_total_wins_and_distinguishes_repairs_from_engine_failure(tmp_path):
    for character in CHARACTERS:
        for ascension in ASCENSIONS:
            name = f"{character}_A{ascension}"
            for seed in range(20):
                pair(tmp_path, seed, run(invalid_outputs=1, repair_attempts=1, repaired_decisions=1),
                     run(seed < 10, floor=46 if ascension == 10 else 45), cell=name)
            save(tmp_path / name / "summary.json", {"wall_seconds": 20})
    report = build_report(tmp_path)
    assert report["completed_pairs"] == report["paired_valid"] == 300
    assert report["aggregate"]["model"]["diagnostics"]["repaired_decisions"]["total"] == 300
    assert report["aggregate"]["active_wall_seconds"] == 300
    assert report["aggregate"]["paired_per_hour"] == 3600
    text = render_markdown(report)
    assert "本轮15格300对已完成：模型0/300胜，老师150/300胜" in text
    assert "全部600局运行摘要未记录引擎崩溃、非法状态" in text
    assert "实际重跑0个配对attempt" in text
    assert "reference原缺少floor" in text
    assert "filename/lineno/function" in text
    assert "训练将提高" not in text


def test_completion_is_read_only_cross_checked_and_never_overrides_seed_data(tmp_path):
    pair(tmp_path, 0, run(), run(True))
    save(tmp_path / "completion.json", {"completed_pairs": 1, "model_wins": 99, "teacher_wins": 1,
         "model_requests": 4, "retained_profile": "retained-only", "retained_profile_health": 200})
    report = build_report(tmp_path)
    assert report["aggregate"]["model"]["wins"] == 0
    assert report["completion_checks"]["model_wins"] is False
    assert report["completion_checks"]["teacher_wins"] is True
    assert any("model_wins" in issue for issue in report["issues"])
    assert "retained-only" in render_markdown(report)


def test_import_and_report_do_not_load_simulator_models_or_clients(tmp_path):
    code = f'''import json, sys
from eval.baseline_report import build_report, render_markdown
render_markdown(build_report({str(tmp_path)!r}))
forbidden = ("sim", "sts2_rs", "torch", "transformers", "openai", "eval.run_baseline", "eval.run_game")
print(json.dumps([name for name in sys.modules if name.split(".")[0] in forbidden or name in forbidden]))
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True, check=True)
    assert json.loads(result.stdout) == []
