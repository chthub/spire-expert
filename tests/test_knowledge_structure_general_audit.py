"""原生审计适配：禁止空检查通过，布尔与整数不能互相替代。"""

import pytest

from datagen.knowledge.structure import general_audit, general_checks, rules


def test_empty_native_audit_fails_closed(monkeypatch):
    monkeypatch.setattr(general_checks, "audit", lambda: {"cases": []})
    with pytest.raises(ValueError, match="不得为空"):
        general_audit.audit_sampling(rules.inventory(), 18)


def test_boolean_observation_is_not_an_integer_match(monkeypatch):
    case = {
        "id": "type_mismatch",
        "topic_ids": ["hand_limit"],
        "game_version": "v0.111.0",
        "seed": 20,
        "setup": {},
        "steps": [],
        "observed": {"limit": True},
        "expected": {"limit": 1},
        "status": "passed",
    }
    monkeypatch.setattr(general_checks, "audit", lambda: {"cases": [case]})
    report = general_audit.audit_sampling(rules.inventory(), 18)
    assert report["status"] == "failed"
    assert report["passed_checks"] == 0
    assert report["cases"][0]["observations"][0]["status"] == "failed"


def test_unknown_topic_is_not_silently_counted(monkeypatch):
    monkeypatch.setattr(
        general_checks,
        "audit",
        lambda: {"cases": [{"id": "unknown", "topic_ids": ["missing"]}]},
    )
    with pytest.raises(ValueError, match="未知规则"):
        general_audit.audit_sampling(rules.inventory(), 18)
