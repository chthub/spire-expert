"""三arm离线审计回归：禁止网络，检查执行使用mock，不修改旧产物。"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import socket
from pathlib import Path

import pytest

import datagen.knowledge.writer_modes_review as m


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("离线审计不得访问作者或审稿模型")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    source = tmp_path / "modes_v1"
    shutil.copytree(m.SOURCE / "frozen", source / "frozen")
    shutil.copyfile(m.SOURCE / "manifest.json", source / "manifest.json")
    for arm in ("off", "medium"):
        for name in ("merged.json", "normalized_results.json", "rpc/results.json"):
            target = source / arm / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(m.SOURCE / arm / name, target)
    monkeypatch.setattr(m, "SOURCE", source)
    monkeypatch.setattr(m, "OUTPUT", source / "review_v1")
    return source / "review_v1"


def singleton_response(directory):
    return {
        "groups": [
            {
                "arm": d["arm"],
                "entity_id": d["entity_id"],
                "claim_ids": [c["id"]],
                "relation": "equivalent",
            }
            for d in m._load(directory / "semantic_dedup_input.json")["documents"]
            for c in d["claims"]
        ]
    }


def claim(identity="c001", **extra):
    material = next(x for x in m._source_materials() if x["entity_id"] == "SURVIVOR")
    return {
        "id": identity,
        "text": "完整原始正文。",
        "evidence_ids": [material["evidence"][0]["id"]],
        "check_ids": [],
        "check_specs": [],
        "qa": {"question": "应如何处理？", "answer": "原始答案。"},
        "exam": {
            "question": "哪项正确？",
            "options": dict(zip("ABCD", ("甲", "乙", "丙", "丁"), strict=True)),
            "answer": "A",
        },
        **extra,
    }


def set_off_candidates(claims, duplicate=None):
    path = m.SOURCE / "off/merged.json"
    raw = m._load(path)
    raw["metadata"] = {"duplicates": [] if duplicate is None else [duplicate]}
    for doc in raw["documents"]:
        doc["claims"] = copy.deepcopy(claims) if doc["entity_id"] == "SURVIVOR" else []
    path.write_text(json.dumps(raw, ensure_ascii=False))


def mock_bind(monkeypatch, status=None):
    calls = []

    def bind(packet, draft):
        calls.append(copy.deepcopy(draft))
        packet["generated_checks"] = []
        material = {item["entity_id"]: item for item in packet["materials"]}
        for doc in draft["documents"]:
            preset = {c["id"] for c in material[doc["entity_id"]]["check_catalog"]}
            for item in doc["claims"]:
                item["check_ids"] = [
                    identity for identity in item["check_ids"] if identity in preset
                ]
        if status is not None:
            for doc in draft["documents"]:
                for item in doc["claims"]:
                    ident = f"test.{item['id']}"
                    item["check_ids"].append(ident)
                    packet["generated_checks"].append(
                        {
                            "entity_id": doc["entity_id"],
                            "id": ident,
                            "description": item["text"],
                            "status": status,
                            "observations": [],
                            "reason": None
                            if status == "passed"
                            else "快照越界，原始配置失败",
                            "execution": {
                                "status": status,
                                "reason": None
                                if status == "passed"
                                else "快照越界，原始配置失败",
                            },
                        }
                    )

    monkeypatch.setattr(m.auto_checks, "bind_checks", bind)
    return calls


def prepare_off(workspace, monkeypatch, claims=None, status=None, merge=False):
    set_off_candidates([claim()] if claims is None else claims)
    m.prepare(workspace)
    response = singleton_response(workspace)
    if merge:
        groups = [
            g
            for g in response["groups"]
            if g["arm"] == "off" and g["entity_id"] == "SURVIVOR"
        ]
        response["groups"] = [g for g in response["groups"] if g not in groups]
        response["groups"].append(
            {**groups[0], "claim_ids": [g["claim_ids"][0] for g in reversed(groups)]}
        )
    m.apply_semantic_groups(response, workspace)
    calls = mock_bind(monkeypatch, status)
    requests = m.prepare_reviews("off", workspace)
    return requests, calls


def write_reviews(workspace, requests, changes=None):
    for request in requests:
        draft = m._load(workspace / "off/reviews" / f"{request['id']}.draft.json")
        docs = []
        for doc in draft["documents"]:
            decisions = []
            for item in doc["claims"]:
                decision = {
                    "id": item["id"],
                    "verdict": "成立",
                    "factual_verdict": "成立",
                    "qa_verdict": "成立",
                    "exam_verdict": "成立",
                    "check_verdict": "仅复核",
                    "reason": "材料支持原文。",
                    "check_reason": "仅以源码核验。",
                    "error_kinds": [],
                }
                if changes:
                    decision.update(changes.get(item["id"], {}))
                decisions.append(decision)
            docs.append(
                {
                    "entity_id": doc["entity_id"],
                    "summary_verdict": "成立",
                    "claims": decisions,
                }
            )
        m._save(Path(request["response_path"]), {"documents": docs})


def test_prepare_freezes_raw_minimal_semantic_input_and_does_not_execute(
    workspace, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("prepare不能执行检查")

    monkeypatch.setattr(m.auto_checks, "bind_checks", forbidden)
    originals = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in m.SOURCE.rglob("*")
        if p.is_file()
    }
    result = m.prepare(workspace)
    assert Path(result["semantic_dedup_input"]).exists()
    value = m._load(workspace / "semantic_dedup_input.json")
    assert {d["arm"] for d in value["documents"]} == set(m.ARMS)
    assert len(value["documents"]) == 60
    assert all(
        set(c) == {"text", "id"} for d in value["documents"] for c in d["claims"]
    )
    assert len(m._load(workspace / "gpt/raw.json")["documents"]) == 20
    assert len(m._load(workspace / "off/author_failures.json")) == 1
    assert len(m._load(workspace / "medium/author_failures.json")) == 3
    assert all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha
        for p, sha in originals.items()
    )
    with pytest.raises(ValueError, match="禁止覆盖"):
        m.prepare(workspace)
    with pytest.raises(ValueError, match="新的review_v1"):
        m.prepare(m.SOURCE / "off")


@pytest.mark.parametrize(
    "kind",
    ["missing", "duplicate", "unknown_arm", "unknown_entity", "unknown_id", "partial"],
)
def test_semantic_groups_validate_entire_input_before_writing(workspace, kind):
    m.prepare(workspace)
    response = singleton_response(workspace)
    if kind == "missing":
        response["groups"].pop()
    elif kind == "duplicate":
        response["groups"].append(response["groups"][0])
    elif kind == "unknown_arm":
        response["groups"][0]["arm"] = "foreign"
    elif kind == "unknown_entity":
        response["groups"][0]["entity_id"] = "foreign"
    elif kind == "unknown_id":
        response["groups"][0]["claim_ids"] = ["foreign"]
    else:
        response["groups"][0]["relation"] = "partial"
    with pytest.raises(ValueError):
        m.apply_semantic_groups(response, workspace)
    assert not (workspace / "semantic_dedup_response.json").exists()
    assert not (workspace / "gpt/deduped.json").exists()


def test_review_all_versions_not_just_semantic_preview(workspace, monkeypatch):
    first, second = (
        claim(),
        claim("c002", qa={"question": "另一问句？", "answer": "另一完整答案。"}),
    )
    requests, calls = prepare_off(workspace, monkeypatch, [first, second], merge=True)
    preview = next(
        d
        for d in m._load(workspace / "off/deduped.json")["documents"]
        if d["entity_id"] == "SURVIVOR"
    )
    assert preview["claims"] == [first]
    assert len(calls) == 2
    draft = m._load(workspace / "off/reviews" / f"{requests[0]['id']}.draft.json")
    assert draft["documents"][0]["claims"] == [first, second]
    write_reviews(
        workspace,
        requests,
        {
            "c001": {
                "verdict": "不成立",
                "qa_verdict": "不成立",
                "error_kinds": ["qa_error"],
            }
        },
    )
    results = m.assemble_arm("off", workspace)
    assert [c["id"] for r in results for d in r["documents"] for c in d["claims"]] == [
        "c002"
    ]
    assert len(m._load(workspace / "off/candidate_verdicts.json")) == 2
    assert m._load(workspace / "off/candidate_errors.json")["review_error_counts"] == {
        "qa_error": 1
    }
    with pytest.raises(ValueError, match="禁止覆盖"):
        m.assemble_arm("off", workspace)


def test_restore_same_text_different_full_candidate_before_review(
    workspace, monkeypatch
):
    first = claim()
    other = claim(
        "original_id", qa={"question": "另一个问句？", "answer": "另一个答案。"}
    )
    duplicate = {
        "entity_id": "SURVIVOR",
        "merged_id": "c001",
        "original_id": "original_id",
        "result_index": 2,
        "sample": 2,
        "claim": other,
    }
    set_off_candidates([first], duplicate)
    m.prepare(workspace)
    mock_bind(monkeypatch)
    requests = m.prepare_reviews("off", workspace)  # 可以和外部语义分组并行准备。
    draft = m._load(workspace / "off/reviews" / f"{requests[0]['id']}.draft.json")
    assert len(draft["documents"][0]["claims"]) == 2
    recovered = draft["documents"][0]["claims"][1]
    assert recovered["qa"] == other["qa"] and recovered["id"] == "c001__dup001"
    assert (
        m._load(workspace / "off/candidate_provenance.json")[1]["semantic_claim_id"]
        == "c001"
    )


def test_prompt_blind_extended_schema_and_taxonomy_does_not_mutate_global():
    schema = copy.deepcopy(m.p.REVIEW_SCHEMA)
    packet = {"materials": [], "arm": "SECRET_AUTHOR_ARM", "generated_checks": []}
    draft = {
        "documents": [
            {
                "entity_id": "X",
                "summary": "概括",
                "arm": "SECRET_AUTHOR_ARM",
                "claims": [],
            }
        ],
        "arm": "SECRET_AUTHOR_ARM",
    }
    messages = m.review_messages(packet, draft)
    assert "SECRET_AUTHOR_ARM" not in m.p.compact(messages)
    assert m.EXAM_RULE in messages[0]["content"]
    assert "默认前提不算missing_condition" in messages[0]["content"]
    assert "检查配置错误单列check_error" in messages[0]["content"]
    claim_schema = json.loads(messages[1]["content"])["输出结构"]["documents"][0][
        "claims"
    ][0]
    assert {
        "factual_verdict",
        "error_kinds",
        "verdict",
        "qa_verdict",
        "exam_verdict",
        "check_verdict",
        "reason",
    } <= set(claim_schema)
    assert m.p.REVIEW_SCHEMA == schema


def test_unknown_references_not_silently_replaced(workspace, monkeypatch):
    requests, calls = prepare_off(
        workspace,
        monkeypatch,
        [claim(check_ids=["invented"], evidence_ids=["invented_evidence"])],
    )
    assert requests == [] and calls == []
    errors = m._load(workspace / "off/structural_reference_errors.json")
    assert errors[0]["claim"]["check_ids"] == ["invented"]
    assert {e["field"] for e in errors[0]["errors"]} == {"evidence_ids"}


@pytest.mark.parametrize("status", ["failed", "rejected", "review_only"])
def test_execution_failure_cannot_be_downgraded_to_source_only(
    workspace, monkeypatch, status
):
    requests, _ = prepare_off(workspace, monkeypatch, status=status)
    packet = m._load(workspace / "off/checked_packet.json")
    assert packet["generated_checks"][0]["execution"]["status"] == status
    assert (
        m._load(workspace / "off/check_execution_failures.json")[0]["reason"]
        == "快照越界，原始配置失败"
    )
    write_reviews(workspace, requests)
    results = m.assemble_arm("off", workspace)
    assert not any(r["documents"] for r in results)
    rejected = m._load(workspace / "off/candidate_results.json")[0]["rejected"][0]
    assert rejected["review"]["factual_verdict"] == "成立"
    assert (
        rejected["review"]["verdict"] == "成立"
    )  # 不改审稿原裁定；执行失败独立阻止存活。


def test_binding_exception_preserves_reason_and_full_original(workspace, monkeypatch):
    set_off_candidates([claim()])
    m.prepare(workspace)

    def broken(packet, draft):
        raise TypeError("原始参数类型错误")

    monkeypatch.setattr(m.auto_checks, "bind_checks", broken)
    assert m.prepare_reviews("off", workspace) == []
    error = m._load(workspace / "off/binding_failures.json")[0]
    assert error["reason"] == "原始参数类型错误" and error["claim"] == claim()


def test_source_fingerprint_prevalidation_failure_saved_before_engine(
    workspace, monkeypatch
):
    set_off_candidates([claim()])
    m.prepare(workspace)
    mock_bind(monkeypatch)

    def changed(*args):
        raise ValueError("生产源码已变更，必须重新抽取与复核")

    monkeypatch.setattr(m.p, "validate_draft", changed)
    with pytest.raises(ValueError, match="生产源码"):
        m.prepare_reviews("off", workspace)
    assert "生产源码" in m._load(workspace / "off/preparation_failure.json")["reason"]


def test_frozen_review_message_tampering_refused(workspace, monkeypatch):
    requests, _ = prepare_off(workspace, monkeypatch)
    path = workspace / "off/reviews" / f"{requests[0]['id']}.messages.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA改变"):
        m.assemble_arm("off", workspace)


def test_review_original_decision_and_invalid_taxonomy_preserved(
    workspace, monkeypatch
):
    requests, _ = prepare_off(workspace, monkeypatch)
    write_reviews(
        workspace,
        requests,
        {
            "c001": {
                "verdict": "不成立",
                "factual_verdict": "不成立",
                "error_kinds": ["wording"],
            }
        },
    )
    path = Path(requests[0]["response_path"])
    before = path.read_bytes()
    with pytest.raises(ValueError, match="正文不成立"):
        m.assemble_arm("off", workspace)
    assert path.read_bytes() == before
    assert "正文不成立" in m._load(workspace / "off/assembly_failure.json")["reason"]


def test_conflicting_factual_group_is_not_hidden_by_selecting_true(
    workspace, monkeypatch
):
    requests, _ = prepare_off(
        workspace, monkeypatch, [claim(), claim("c002")], merge=True
    )
    write_reviews(
        workspace,
        requests,
        {
            "c002": {
                "verdict": "不成立",
                "factual_verdict": "不成立",
                "error_kinds": ["missing_condition"],
                "reason": "源码中的具体触发条件未满足。",
            }
        },
    )
    results = m.assemble_arm("off", workspace)
    assert not any(r["documents"] for r in results)
    conflicts = m._load(workspace / "off/conflicting_groups.json")
    assert len(conflicts) == 1
    assert {
        r["review"]["factual_verdict"] for r in conflicts[0]["candidate_verdicts"]
    } == {"成立", "不成立"}
    assert len(m._load(workspace / "off/candidate_verdicts.json")) == 2


def test_evidence_priority_then_sampling_order(workspace):
    set_off_candidates([claim("c001"), claim("c002"), claim("c003")])
    m.prepare(workspace)
    response = singleton_response(workspace)
    off_groups = [g for g in response["groups"] if g["arm"] == "off"]
    response["groups"] = [g for g in response["groups"] if g["arm"] != "off"] + [
        {**off_groups[0], "claim_ids": ["c003", "c002", "c001"]}
    ]
    m.apply_semantic_groups(response, workspace)
    _, provenance = m._all_candidates("off", workspace)
    m._save(workspace / "off/candidate_provenance.json", provenance)
    candidates = [
        {
            "documents": [
                {
                    "entity_id": "SURVIVOR",
                    "claims": [
                        {
                            "id": "c001",
                            "verification": "仅复核",
                            "engine_results": [{"status": "passed"}],
                        },
                        {
                            "id": "c002",
                            "verification": "引擎实证",
                            "engine_results": [{"status": "passed"}],
                        },
                        {
                            "id": "c003",
                            "verification": "引擎实证",
                            "engine_results": [{"status": "passed"}],
                        },
                    ],
                }
            ],
            "per_entity": [],
        }
    ]
    verdicts = [
        {
            "entity_id": "SURVIVOR",
            "candidate_id": i,
            "review": {"factual_verdict": "成立"},
        }
        for i in ("c001", "c002", "c003")
    ]
    final, selections, conflicts = m.select_semantic_groups(
        "off", workspace, candidates, verdicts
    )
    assert not conflicts and selections[-1]["selected_candidate_id"] == "c002"
    assert final[0]["documents"][0]["claims"][0]["id"] == "c002"


def test_chunking_respects_five_entities_and_byte_limit(monkeypatch):
    materials = [
        {"entity_id": str(i), "check_catalog": [], "evidence": []} for i in range(6)
    ]
    packet = {"auto_checks": True, "materials": materials, "generated_checks": []}
    docs = [
        {
            "entity_id": str(i),
            "summary": "概括",
            "claims": [{"id": "c1", "text": "原文"}],
        }
        for i in range(6)
    ]
    chunks = m._review_chunks(packet, {"documents": docs})
    assert [len(draft["documents"]) for _, draft, _ in chunks] == [5, 1]
    long = {
        "entity_id": "0",
        "summary": "概括",
        "claims": [
            {"id": "c1", "text": "长原文" * 200},
            {"id": "c2", "text": "长原文" * 200},
        ],
    }
    limit = (
        m.p.check_input(m._part(packet, [{**long, "claims": long["claims"][:1]}])[2])
        + 30
    )
    monkeypatch.setattr(m.p, "INPUT_BYTES", limit)
    split = m._review_chunks(packet, {"documents": [long]})
    assert len(split) == 2
    assert [
        c["id"]
        for _, draft, _ in split
        for d in draft["documents"]
        for c in d["claims"]
    ] == ["c1", "c2"]
    assert all(m.p.check_input(messages) <= limit for _, _, messages in split)


def archived_v1_reference_rejection(workspace):
    """直接构造已归档v1错误拒绝资料，仅测试旧诊断兼容；不改变生产绑定策略。"""
    original = claim(check_ids=["unknown-check"])
    set_off_candidates([original])
    m.prepare(workspace)
    m.apply_semantic_groups(singleton_response(workspace), workspace)
    raw, provenance = m._all_candidates("off", workspace)
    target = workspace / "off"
    values = {
        "all_candidates_raw": raw,
        "candidate_provenance": provenance,
        "structural_reference_errors": [
            {
                "entity_id": "SURVIVOR",
                "claim": original,
                "kind": "structural_reference_error",
                "errors": [
                    {
                        "field": "check_ids",
                        "kind": "unknown_reference",
                        "ids": ["unknown-check"],
                    }
                ],
                "reason": "归档v1错误胶水：曾抢先拒绝临时check_id",
            }
        ],
        "constraint_rejected": [],
        "prevalidation_rejected": [],
        "binding_failures": [],
        "check_execution_failures": [],
        "review_requests": [],
    }
    for name, value in values.items():
        m._save(target / f"{name}.json", value)
    m._save(
        target / "review_manifest.json",
        {f"{name}.json": m._sha(target / f"{name}.json") for name in values},
    )


def test_diagnostic_keeps_unknown_ids_errors_and_original_normal_snapshots(
    workspace, monkeypatch
):
    archived_v1_reference_rejection(workspace)
    base = workspace / "off"
    original = {
        name: m._sha(base / name) for name in m._load(base / "review_manifest.json")
    }
    original["review_manifest.json"] = m._sha(base / "review_manifest.json")

    def forbidden(*args, **kwargs):
        pytest.fail("诊断不得绑定检查、调用p.validate_draft或p.assemble")

    monkeypatch.setattr(m.auto_checks, "bind_checks", forbidden)
    monkeypatch.setattr(m.p, "validate_draft", forbidden)
    monkeypatch.setattr(m.p, "assemble", forbidden)
    requests = m.prepare_diagnostic_reviews("off", workspace)
    assert len(requests) == 1
    request = requests[0]
    body = json.loads(request["messages"][1]["content"])
    assert body["待审"]["documents"][0]["claims"][0]["check_ids"] == ["unknown-check"]
    error = m._load(base / "structural_reference_errors.json")[0]
    assert body["实际执行结果"][0]["observations"] == error
    assert body["实际执行结果"][0]["reason"] == error["reason"]
    assert "不参与p.assemble" in body["诊断范围"]
    assert request["diagnostic_only"] and not request["assembly_eligible"]
    assert not Path(request["response_path"]).exists()
    assert request["input_byte_bound"] <= 49152 and len(request["entity_ids"]) <= 5
    assert all(m._sha(base / name) == sha for name, sha in original.items())
    with pytest.raises(ValueError, match="禁止覆盖"):
        m.prepare_diagnostic_reviews("off", workspace)


def test_diagnostic_unknown_evidence_is_not_repaired(workspace, monkeypatch):
    prepare_off(
        workspace,
        monkeypatch,
        [claim(check_ids=["unknown-check"], evidence_ids=["unknown-evidence"])],
    )
    with pytest.raises(ValueError, match="合法冻结evidence"):
        m.prepare_diagnostic_reviews("off", workspace)
    target = workspace / "off/diagnostic_reviews"
    assert m._load(target / "raw.json")["documents"][0]["claims"][0][
        "evidence_ids"
    ] == ["unknown-evidence"]
    assert "合法冻结evidence" in m._load(target / "preparation_failure.json")["reason"]
    assert not (target / "review_requests.json").exists()


def test_diagnostic_still_checks_real_source_fingerprint(workspace, monkeypatch):
    archived_v1_reference_rejection(workspace)
    material = next(x for x in m._source_materials() if x["entity_id"] == "SURVIVOR")
    changed_source = m.p.ROOT / material["evidence"][0]["path"]
    real_sha = m._sha
    monkeypatch.setattr(
        m, "_sha", lambda path: "changed" if path == changed_source else real_sha(path)
    )
    with pytest.raises(ValueError, match="源码指纹"):
        m.prepare_diagnostic_reviews("off", workspace)
    failure = m._load(workspace / "off/diagnostic_reviews/preparation_failure.json")
    assert "源码指纹" in failure["reason"]


def test_diagnostic_response_never_resurrects_structural_rejection(
    workspace, monkeypatch
):
    archived_v1_reference_rejection(workspace)
    requests = m.prepare_diagnostic_reviews("off", workspace)
    response = {
        "documents": [
            {
                "entity_id": "SURVIVOR",
                "summary_verdict": "成立",
                "claims": [
                    {
                        "id": "c001",
                        "verdict": "成立",
                        "factual_verdict": "成立",
                        "qa_verdict": "成立",
                        "exam_verdict": "成立",
                        "check_verdict": "仅复核",
                        "reason": "仅用于诊断事实。",
                        "check_reason": "保留原始结构拒绝状态。",
                        "error_kinds": ["check_error"],
                    }
                ],
            }
        ]
    }
    m._validate_review(response, m._load(workspace / "off/diagnostic_reviews/raw.json"))
    m._save(Path(requests[0]["response_path"]), response)
    assert m.assemble_arm("off", workspace) == []
    assert m._load(workspace / "off/candidate_verdicts.json") == []
    assert (
        m._load(workspace / "off/candidate_errors.json")[
            "reviewed_candidates_denominator"
        ]
        == 0
    )
    assert (
        m._load(workspace / "off/group_selection.json")[-1]["status"]
        == "no_passing_candidate"
    )


def test_real_unknown_inline_check_id_is_bound_before_validate(workspace, monkeypatch):
    # 使用真实medium作者的原始临时ID和inline spec，实际执行原生模拟器，不mock结果。
    raw = m._load(m.SOURCE / "medium/merged.json")
    original = copy.deepcopy(
        next(
            c
            for d in raw["documents"]
            if d["entity_id"] == "SURVIVOR"
            for c in d["claims"]
            if c["id"] == "c001"
        )
    )
    assert original["check_ids"] == ["sv-check-1"] and original["check_specs"]
    set_off_candidates([original])
    m.prepare(workspace)
    real_bind = m.auto_checks.bind_checks
    real_validate = m.p.validate_draft
    events = []

    def bind(packet, draft):
        events.append("bind")
        return real_bind(packet, draft)

    def validate(packet, draft):
        if any(d["claims"] for d in draft["documents"]):
            events.append("validate")
            assert all(
                "sv-check-1" not in c["check_ids"]
                for d in draft["documents"]
                for c in d["claims"]
            )
        return real_validate(packet, draft)

    monkeypatch.setattr(m.auto_checks, "bind_checks", bind)
    monkeypatch.setattr(m.p, "validate_draft", validate)
    requests = m.prepare_reviews("off", workspace)
    assert requests and events[0:2] == ["bind", "validate"]
    packet = m._load(workspace / "off/checked_packet.json")
    execution = packet["generated_checks"][0]["execution"]
    assert execution["status"] == "passed"
    assert execution["source"]["kind"] == "engine_execution"
    normalization = m._load(workspace / "off/check_id_normalizations.json")[0]
    assert normalization["original_check_ids"] == ["sv-check-1"]
    assert normalization["normalized_check_ids"] == ["survivor.c001.0"]
    checked = next(
        d
        for d in m._load(workspace / "off/checked_draft.json")["documents"]
        if d["entity_id"] == "SURVIVOR"
    )["claims"][0]
    assert all(
        checked[k] == original[k]
        for k in ("text", "qa", "exam", "check_specs", "evidence_ids")
    )
    assert m._load(workspace / "off/structural_reference_errors.json") == []
