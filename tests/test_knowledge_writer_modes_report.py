"""三arm报告纯离线回归；不发请求，不读真实会话，不改真实报告。"""

from __future__ import annotations

import copy
import csv
import io
import json
import socket
from pathlib import Path
from typing import Any

import pytest

import datagen.knowledge.writer_modes_report as m


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("报告不得访问模型或网络")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


def verdict(identity, factual="成立", errors=None) -> dict[str, Any]:
    return {
        "id": identity,
        "verdict": "成立" if factual == "成立" else factual,
        "factual_verdict": factual,
        "qa_verdict": "成立",
        "exam_verdict": "成立",
        "check_verdict": "仅复核",
        "reason": "保留原始裁定。",
        "check_reason": "只参考已有记录。",
        "error_kinds": [] if errors is None else errors,
    }


def candidate(identity, review, structural=False) -> dict[str, Any]:
    stages = {
        k: []
        for k in (
            "constraint",
            "structural_reference",
            "prevalidation",
            "binding",
            "check_execution",
        )
    }
    if structural:
        stages["structural_reference"] = [{"reason": "未知check_id，不替换"}]
    return {
        "entity_id": "E00",
        "candidate_id": identity,
        "semantic_claim_id": identity,
        "review": review,
        "pre_review_or_execution_errors": stages,
    }


def usage():
    return {"input": 5, "cacheRead": 2, "cacheWrite": 1, "output": 3, "totalTokens": 11}


def data_fixture() -> dict[str, Any]:
    materials = [
        {
            "entity_id": f"E{i:02}",
            "name_zh": f"实体{i}",
            "category": "cards",
            "evidence": [],
        }
        for i in range(20)
    ]
    batches = [
        {
            "id": f"batch_{i:03}",
            "entity_ids": [r["entity_id"] for r in materials[i * 5 : i * 5 + 5]],
        }
        for i in range(4)
    ]
    data: dict[str, Any] = {
        "ready": True,
        "input_sha256": {},
        "materials": materials,
        "batches": batches,
        "arms": {},
        "diagnostics": [],
        "ledger": [],
        "paid_model_timings": [],
    }
    data["gpt_reference"] = [
        {
            "usage": {
                "input": 17100,
                "cacheRead": 0,
                "cacheWrite": 0,
                "output": 30 + int(i == 3),
                "totalTokens": 17130 + int(i == 3),
            }
        }
        for i in range(4)
    ]
    data["gpt_timing"] = {
        "writer_tokens_reference": 68521,
        "model_response_wall_seconds": 40,
        "batches": [
            {**b, "duration_seconds": (i + 1) * 10} for i, b in enumerate(batches)
        ],
    }
    for arm in m.ARMS:
        primary = [candidate("c0", verdict("c0"))]
        if arm == "gpt":
            primary.append(
                candidate("c1", verdict("c1", "不成立", ["missing_condition"]))
            )
        elif arm == "off":
            primary.append(
                candidate(
                    "c1",
                    {
                        **verdict("c1", errors=["wording", "qa_error", "exam_error"]),
                        "verdict": "不成立",
                        "qa_verdict": "不成立",
                    },
                )
            )
        else:
            primary.extend(candidate(f"d{i}", None, True) for i in range(1, 6))
        groups = [
            {
                "group_id": f"{arm}_{r['candidate_id']}",
                "entity_id": "E00",
                "semantic_claim_ids": [r["candidate_id"]],
                "selected_candidate_id": "c0" if r["candidate_id"] == "c0" else None,
                "status": "selected"
                if r["candidate_id"] == "c0"
                else "no_passing_candidate",
            }
            for r in primary
        ]
        if arm == "off":
            groups = [{**groups[0], "semantic_claim_ids": ["c0", "c1"]}]
        kept: dict[str, Any] = {
            "id": "c0",
            "text": "完整候选",
            "review": copy.deepcopy(primary[0]["review"]),
            "verification": "引擎实证" if arm == "gpt" else "仅复核",
            "engine_results": [{"status": "passed"}] if arm == "gpt" else [],
        }
        if arm == "gpt":
            kept["review"]["check_verdict"] = "实证匹配"
        source: dict[str, Any] = {
            "candidate_audit": primary,
            "candidate_verdicts": [
                {
                    "entity_id": r["entity_id"],
                    "candidate_id": r["candidate_id"],
                    "request_id": "review_000",
                    "review": copy.deepcopy(r["review"]),
                }
                for r in primary
                if r["review"] is not None
            ],
            "candidate_errors": {"raw_candidates_denominator": len(primary)},
            "group_selection": groups,
            "results": [{"documents": [{"entity_id": "E00", "claims": [kept]}]}],
            "all_candidates_raw": {
                "documents": [
                    {
                        "entity_id": "E00",
                        "summary": "原概括",
                        "claims": [
                            {
                                "id": r["candidate_id"],
                                "text": f"原文{r['candidate_id']}",
                                "qa": {"question": "原问", "answer": "原答"},
                            }
                            for r in primary
                        ],
                    }
                ]
            },
        }
        if arm != "gpt":
            rpc = [
                {
                    "request_id": batch["id"],
                    "sample": sample,
                    "status": "success",
                    "latency_seconds": (sample + 1) * 5,
                    "started_at": 100 + index * 0.001,
                    "ended_at": 100 + index * 0.001 + (sample + 1) * 5,
                    "reasoning_present": arm == "medium",
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 3,
                        "total_tokens": 5,
                    },
                }
                for index, (batch, sample) in enumerate(
                    (b, s) for b in batches for s in range(3)
                )
            ]
            source["rpc"] = rpc
            source["normalized"] = [
                {
                    "normalized_status": "bad_json"
                    if i < (1 if arm == "off" else 3)
                    else "success"
                }
                for i in range(12)
            ]
            source["entity_statistics"] = []
            source["statistics"] = {
                "wall_seconds": 20,
                "usage": {
                    key: {
                        "observed_sum": total,
                        "known_calls": 12 if total is not None else 0,
                        "missing_calls": 0 if total is not None else 12,
                    }
                    for key, total in (
                        ("prompt_tokens", 24),
                        ("completion_tokens", 36),
                        ("total_tokens", 60),
                        ("reasoning_tokens", None),
                    )
                },
                "settings": {
                    "temperature": 0.7 if arm == "off" else 1,
                    "top_p": 0.8 if arm == "off" else 0.95,
                    "top_k": 20,
                    "presence_penalty": 1.5 if arm == "off" else 0,
                    "max_tokens": 8192 if arm == "off" else 16384,
                },
            }
        source["candidate_results"] = copy.deepcopy(source["results"])
        for index, row in enumerate(primary):
            row["sampling_order"] = [0, index]
        data["arms"][arm] = source
    for i in range(1, 6):
        factual = "不成立" if i == 2 else "无法判断" if i == 3 else "成立"
        errors = ["check_error"] + (
            ["factual_error"] if i == 2 else ["unsupported"] if i == 3 else []
        )
        data["diagnostics"].append(
            {
                "arm": "medium",
                "entity_id": "E00",
                "candidate_id": f"d{i}",
                "review": verdict(f"d{i}", factual, errors),
                "source": f"diagnostic_{i:03}.response.json",
            }
        )
    entries = [
        (
            "review",
            arm,
            f"{arm}/reviews/review_000.response.json",
            [r["entity_id"] for r in materials[:5]],
            10,
        )
        for arm in m.ARMS
    ]
    entries += [("semantic_dedup", "semantic", "semantic_model_response.json", [], 30)]
    entries += [
        (
            "diagnostic_review",
            "medium",
            f"medium/diagnostic_reviews/reviews/diagnostic_{i:03}.response.json",
            ["E00", "E01"],
            20,
        )
        for i in range(5)
    ]
    for i, (stage, arm, request, ids, duration) in enumerate(entries):
        entry = {
            "stage": stage,
            "arm": arm,
            "request_id": request,
            "session_id": f"fake-session-{i}",
            "entity_ids": ids,
            "usage": usage(),
        }
        data["ledger"].append(entry)
        data["paid_model_timings"].append(
            {k: copy.deepcopy(v) for k, v in entry.items() if k != "usage"}
            | {"duration_seconds": duration}
        )
    return data


def test_fact_counts_are_not_format_or_structural_error_counts():
    data = data_fixture()
    before = copy.deepcopy(data)
    report = m.build_report(data)
    assert data == before and report["ready"]
    gpt, off, medium = (report["arms"][a] for a in m.ARMS)
    assert gpt["candidate_counts"]["factual_false"] == 1
    assert off["candidate_counts"]["factual_false"] == 0
    assert off["review_error_kind_candidate_counts"] == {
        "wording": 1,
        "qa_error": 1,
        "exam_error": 1,
    }
    assert medium["candidate_counts"]["structural_reference_error"] == 5
    assert medium["candidate_counts"]["check_error"] == 5
    assert medium["candidate_counts"]["factual_false"] == 1
    assert medium["candidate_counts"]["unsupported"] == 1
    assert medium["candidate_counts"]["diagnostic_reviewed"] == 5
    assert medium["group_counts"]["net_retained"] == 1
    assert len(report["entities"]) == 20


def test_candidate_counts_and_group_counts_separate():
    data = data_fixture()
    source = data["arms"]["off"]
    for row in source["candidate_audit"]:
        row["review"]["error_kinds"] = ["wording"]
    for row in source["candidate_verdicts"]:
        row["review"]["error_kinds"] = ["wording"]
    report = m.build_report(data)
    assert report["arms"]["off"]["review_error_kind_candidate_counts"]["wording"] == 2
    assert report["arms"]["off"]["review_error_kind_group_counts"]["wording"] == 1
    assert report["arms"]["off"]["group_counts"]["net_retained"] == 1


def test_diagnostic_primary_conflict_stops_final_net_report(tmp_path, monkeypatch):
    data = data_fixture()
    data["diagnostics"][0]["review"] = verdict(
        "d1", "不成立", ["missing_condition", "check_error"]
    )
    groups = data["arms"]["medium"]["group_selection"]
    groups[0]["semantic_claim_ids"].append("d1")
    groups[:] = [g for g in groups if g["semantic_claim_ids"] != ["d1"]]
    original = copy.deepcopy(data["arms"]["medium"]["results"])
    report = m.build_report(data)
    assert not report["ready"] and report["status"] == "factual_conflicts"
    assert "arms" not in report
    conflict = report["conflicting_groups"][0]
    assert {r["review_source"] for r in conflict["candidates"]} == {
        "primary",
        "diagnostic",
    }
    assert data["arms"]["medium"]["results"] == original
    monkeypatch.setattr(m, "SOURCE", tmp_path)
    result = m.write_report(report, tmp_path)
    assert result["conflicting_groups"] == 1
    assert (tmp_path / "report_conflicts.json").exists()
    assert (
        not (tmp_path / "report.json").exists()
        and not (tmp_path / "per_entity.csv").exists()
    )


def test_new_budget_includes_diagnostics_and_shared_semantic_excludes_old_writer():
    report = m.build_report(data_fixture())
    cost = report["costs"]
    assert cost["new_paid_gpt_calls"] == 9
    assert cost["new_paid_gpt_usage"] == {
        "input": 45,
        "cacheRead": 18,
        "cacheWrite": 9,
        "output": 27,
        "totalTokens": 99,
    }
    assert (
        cost["new_paid_gpt_by_stage_arm"]["diagnostic/medium"]["usage"]["totalTokens"]
        == 55
    )
    assert (
        cost["new_paid_gpt_by_stage_arm"]["shared_semantic/semantic"]["usage"][
            "totalTokens"
        ]
        == 11
    )
    assert cost["reused_gpt_writer_reference"]["usage"]["totalTokens"] == 68521
    assert cost["reused_gpt_writer_reference"]["included_in_new_budget"] is False


def test_engineering_is_not_claimed_inside_experiment_budget():
    data = data_fixture()
    entry = {
        "stage": "engineering",
        "arm": "engineering",
        "request_id": "engineering.json",
        "session_id": "engineering-session",
        "entity_ids": [],
        "usage": usage(),
    }
    data["ledger"].append(entry)
    data["paid_model_timings"].append({**entry, "duration_seconds": 7})
    cost = m.build_report(data)["costs"]
    assert cost["new_paid_gpt_usage"]["totalTokens"] == 99
    assert (
        cost["other_recorded_calls_excluded_from_experiment"]["usage"]["totalTokens"]
        == 11
    )


def test_failed_author_time_usage_and_real_concurrency_preserved():
    report = m.build_report(data_fixture())
    off, medium = (report["arms"][a]["author_timing"] for a in ("off", "medium"))
    assert off["parse_failed_calls"] == 1 and medium["parse_failed_calls"] == 3
    assert off["parse_failed_calls_denominator"] == 12
    assert off["usage"]["total_tokens"]["observed_sum"] == 60
    assert (
        off["observed_peak_in_flight"] == 12 and off["configured_concurrency_cap"] == 32
    )
    row = report["entities"][0]
    assert row["off_wall_per_entity_amortized_seconds"] == 1
    assert row["off_batch_single_sample_latency_per_entity_amortized_seconds"] == 2
    assert row["gpt_wall_per_entity_amortized_seconds"] == 2
    assert row["gpt_batch_single_sample_latency_per_entity_amortized_seconds"] == 2


def test_paid_review_duration_is_cumulative_apportioned_separate_from_wall():
    report = m.build_report(data_fixture())
    first, second, third = report["entities"][:3]
    assert first["medium_primary_review_model_response_seconds_amortized"] == 2
    assert first["medium_diagnostic_model_response_seconds_amortized"] == 50
    assert first["medium_cumulative_review_model_response_seconds_amortized"] == 52
    assert second["medium_cumulative_review_model_response_seconds_amortized"] == 52
    assert third["medium_cumulative_review_model_response_seconds_amortized"] == 2
    assert first["medium_native_binding_check_seconds"] is None
    timing = report["paid_review_model_response_timing"]
    assert (
        timing["by_stage_arm"]["shared_semantic/semantic"][
            "cumulative_model_response_seconds"
        ]
        == 30
    )
    assert timing["native_binding_check_seconds"] is None


def test_missing_duration_not_zero_and_assistant_duration_parser():
    lines: list[dict[str, Any]] = [
        {"type": "message", "message": {"role": "user", "durationMs": 99999}},
        {"type": "message", "message": {"role": "assistant", "durationMs": 1000}},
        {"type": "message", "message": {"role": "assistant", "durationMs": 2000}},
    ]
    assert (
        m.session_response_timing("\n".join(map(json.dumps, lines)))["duration_seconds"]
        == 3
    )
    lines[-1]["message"].pop("durationMs")
    result = m.session_response_timing("\n".join(map(json.dumps, lines)))
    assert (
        result["duration_seconds"] is None and result["observed_duration_seconds"] == 1
    )
    data = data_fixture()
    data["paid_model_timings"][0]["duration_seconds"] = None
    report = m.build_report(data)
    assert (
        report["entities"][0]["gpt_cumulative_review_model_response_seconds_amortized"]
        is None
    )
    assert (
        report["paid_review_model_response_timing"]["by_stage_arm"][
            "primary_review/gpt"
        ]["missing_duration_requests"]
        == 1
    )


def test_report_csv_has_twenty_wide_three_arm_rows_and_no_overwrite(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(m, "SOURCE", tmp_path)
    report = m.build_report(data_fixture())
    result = m.write_report(report, tmp_path)
    assert result["ready"]
    rows = list(csv.DictReader(io.StringIO((tmp_path / "per_entity.csv").read_text())))
    assert len(rows) == 20
    assert all(f"{a}_factual_false_candidates" in rows[0] for a in m.ARMS)
    assert rows[0]["gpt_native_binding_check_seconds"] == "缺失"
    text = (tmp_path / "report.md").read_text()
    assert "1/12" in text and "3/12" in text
    assert "68,521" in text and "诊断" in text and "累计复核" in text
    before = (tmp_path / "report.json").read_bytes()
    with pytest.raises(ValueError, match="禁止覆盖"):
        m.write_report(report, tmp_path)
    assert (tmp_path / "report.json").read_bytes() == before


def test_duplicate_new_ledger_and_missing_usage_are_rejected():
    data = data_fixture()
    data["ledger"].append(copy.deepcopy(data["ledger"][0]))
    with pytest.raises(ValueError, match="重复"):
        m.build_report(data)
    data = data_fixture()
    data["ledger"][0]["usage"].pop("cacheRead")
    with pytest.raises(ValueError, match="缺失"):
        m.build_report(data)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False))


def minimal_ready_files(root) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    review = root / "review_v1"
    requests: list[dict[str, Any]] = [
        {
            "id": f"diagnostic_{i:03}",
            "response_path": str(
                review
                / "medium/diagnostic_reviews/reviews"
                / f"diagnostic_{i:03}.response.json"
            ),
            "diagnostic_only": True,
            "assembly_eligible": False,
        }
        for i in range(5)
    ]
    save(review / "medium/diagnostic_reviews/review_requests.json", requests)
    for arm in m.ARMS:
        save(
            review / arm / "review_requests.json",
            [{"response_path": str(review / arm / "reviews/review_000.response.json")}],
        )
    ledger = (
        [{"request_id": f"{a}/reviews/review_000.response.json"} for a in m.ARMS]
        + [{"request_id": "semantic_model_response.json"}]
        + [
            {"request_id": str(Path(r["response_path"]).relative_to(review))}
            for r in requests
        ]
    )
    return requests, ledger


def test_readiness_waits_for_all_five_diagnostics_and_each_bill(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "SOURCE", tmp_path)
    requests, ledger = minimal_ready_files(tmp_path)
    for request in requests[:4]:
        path = Path(request["response_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{还在写入的响应")
    status = m.readiness(tmp_path)
    assert not status["ready"] and status["status"] == "diagnostics_pending"
    assert len(status["missing"]) == 1
    m.write_report(status, tmp_path)
    assert not (tmp_path / "report.json").exists()
    save(Path(requests[-1]["response_path"]), {})
    save(tmp_path / "review_v1/gpt_ledger.json", ledger[:-1])
    assert m.readiness(tmp_path)["status"] == "ledger_pending"
    save(tmp_path / "review_v1/gpt_ledger.json", ledger)
    assert m.readiness(tmp_path)["ready"]


def test_input_changes_are_not_silently_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "SOURCE", tmp_path)
    path = tmp_path / "input.json"
    save(path, {})
    report = m.build_report(data_fixture())
    report["input_sha256"] = {"input.json": m._sha(path)}
    save(path, {"changed": True})
    with pytest.raises(ValueError, match="改变"):
        m.write_report(report, tmp_path)
    assert not (tmp_path / "report.json").exists()


def test_rebound_blocks_old_glue_report_even_with_old_diagnostics_ready(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(m, "SOURCE", tmp_path)
    requests, ledger = minimal_ready_files(tmp_path)
    for request in requests:
        save(Path(request["response_path"]), {})
    save(tmp_path / "review_v1/gpt_ledger.json", ledger)
    (tmp_path / "review_v1/rebound_v2").mkdir()
    status = m.readiness(tmp_path)
    assert status["ready"] is False and status["status"] == "rebound_v2_report_pending"
    assert m.write_report(status, tmp_path)["ready"] is False
    assert not (tmp_path / "report.json").exists()
    assert not (tmp_path / "report.md").exists()


def manual_fixture():
    data = data_fixture()
    data["manual_adjudications"] = {
        "policy": "只追加人工最终视图，不改原裁定",
        "decisions": [
            {
                "arm": "off",
                "entity_id": "E00",
                "candidate_id": "c0",
                "final_factual_verdict": "成立",
                "final_exam_verdict": "不成立",
                "final_candidate_eligible": False,
                "error_kinds_add": ["exam_error"],
                "reason": "正文成立，试题条件不全，不能唯一作答。",
            },
            {
                "arm": "gpt",
                "entity_id": "E00",
                "candidate_id": "c1",
                "final_factual_verdict": "不成立",
                "final_candidate_eligible": False,
                "error_kinds_add": ["missing_condition"],
                "reason": "原审已同样判不成立，不重复加错。",
            },
        ],
    }
    return data


def test_adjudication_preserves_original_and_exam_error_not_factual_error(
    tmp_path, monkeypatch
):
    data = manual_fixture()
    before = copy.deepcopy(data)
    report = m.build_report(data)
    assert data == before and report["ready"]
    assert report["original_review_summary"]["off"]["group_counts"]["net_retained"] == 1
    assert report["arms"]["off"]["group_counts"]["net_retained"] == 0
    assert report["arms"]["off"]["candidate_counts"]["factual_false"] == 0
    assert report["arms"]["gpt"]["candidate_counts"]["factual_false"] == 1
    assert [d["status"] for d in report["manual_adjudications"]] == [
        "already_matches",
        "applied",
    ]
    assert report["entities"][0]["off_original_net_retained_groups"] == 1
    assert report["entities"][0]["off_net_retained_groups"] == 0
    monkeypatch.setattr(m, "SOURCE", tmp_path)
    m.write_report(report, tmp_path)
    view = m._load(tmp_path / "adjudicated_results.json")
    assert not any(r["documents"] for r in view["arms"]["off"]["results"])
    manifest = m._load(tmp_path / "report_manifest.json")
    assert "adjudicated_results.json" in manifest["outputs_sha256"]


def test_manual_already_matches_is_not_counted_twice_and_unknown_target_rejected():
    data = manual_fixture()
    report = m.build_report(data)
    unchanged = next(d for d in report["manual_adjudications"] if d["arm"] == "gpt")
    assert unchanged["status"] == "already_matches" and unchanged["field_changes"] == {}
    assert (
        report["arms"]["gpt"]["review_error_kind_candidate_counts"]["missing_condition"]
        == 1
    )
    data["manual_adjudications"]["decisions"][0]["candidate_id"] = "unknown"
    with pytest.raises(ValueError, match="校核对象"):
        m.build_report(data)


def test_invalidated_binding_budget_is_paid_but_separately_labelled():
    data = data_fixture()
    for i, role in enumerate(("invalidated_primary_review", "invalidated_diagnostic")):
        entry = {
            "stage": "review",
            "arm": "medium",
            "request_id": f"invalidated-{i}.json",
            "session_id": f"invalidated-session-{i}",
            "entity_ids": ["E00"],
            "usage": usage(),
            "experiment_role": role,
        }
        data["ledger"].append(entry)
        data["paid_model_timings"].append({**entry, "duration_seconds": 3})
    report = m.build_report(data)
    assert report["costs"]["new_paid_gpt_usage"]["totalTokens"] == 121
    assert (
        report["costs"]["invalidated_binding_order_extra"]["usage"]["totalTokens"] == 22
    )
    assert (
        report["costs"]["valid_review_and_shared_semantic_usage"]["totalTokens"] == 99
    )
    assert report["arms"]["medium"]["candidate_counts"]["factual_false"] == 1


def test_independent_check_is_validation_not_source_of_counts():
    data = manual_fixture()
    data["main_integration_checks"] = {"gpt": {"net_surviving": 999}}
    with pytest.raises(ValueError, match="独立核算"):
        m.build_report(data)
