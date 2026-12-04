"""独立重放只读比较：标签不符、实体不符或没有夹具时必须失败。"""

from types import SimpleNamespace
from typing import Any

import pytest

from datagen.knowledge.batch2 import audit


def monster_domain(seed: int = 23) -> dict[str, Any]:
    return {
        "monsters": {
            "entities": [
                {
                    "entity_id": "TEST",
                    "name": "测试敌人",
                    "evidence": [
                        {
                            "seed": seed,
                            "ascension": 0,
                            "setup": {"enemy_strength": 2, "player_block": 1},
                            "observed": 10,
                        }
                    ],
                }
            ]
        }
    }


def test_replay_compares_actual_result_and_keeps_seed(monkeypatch):
    calls = []

    def calculation(*args):
        calls.append(args)
        return {"observed": 10}

    monkeypatch.setattr(
        audit.importlib,
        "import_module",
        lambda _: SimpleNamespace(calculation=calculation),
    )
    result = audit.replay_spot_checks(monster_domain(), per_category=1)
    assert calls == [("TEST", 0, 23, 2, 1)]
    assert result[0]["expected"] == result[0]["observed"] == 10
    assert result[0]["seed"] == 23


def test_replay_mismatch_fails_without_replacing_label(monkeypatch):
    monkeypatch.setattr(
        audit.importlib,
        "import_module",
        lambda _: SimpleNamespace(calculation=lambda *a: {"observed": 11}),
    )
    domain = monster_domain()
    with pytest.raises(ValueError, match="与标签不一致"):
        audit.replay_spot_checks(domain, per_category=1)
    assert domain["monsters"]["entities"][0]["evidence"][0]["observed"] == 10


def test_reserved_seed_is_rejected_before_execution(monkeypatch):
    def calculation(*args):
        raise AssertionError("不应执行评测种子")

    monkeypatch.setattr(
        audit.importlib,
        "import_module",
        lambda _: SimpleNamespace(calculation=calculation),
    )
    with pytest.raises(ValueError, match="评测保留种子"):
        audit.replay_spot_checks(monster_domain(seed=1), per_category=1)


@pytest.mark.parametrize("changed", [False, True])
def test_cached_json_deck_signature_matches_tuple_but_still_checks_upgrade(
    monkeypatch, changed
):
    saved = {
        "hp": 10,
        "max_hp": 10,
        "gold": 0,
        "deck": [["StrikeIronclad", False]],
        "relics": [],
        "potions": [],
        "enchants": [],
    }
    replayed = {**saved, "deck": [("StrikeIronclad", changed)]}
    monkeypatch.setattr(
        audit.importlib,
        "import_module",
        lambda _: SimpleNamespace(execute=lambda *args, **kwargs: {"after": replayed}),
    )
    domain = {
        "events": {
            "entities": [
                {
                    "entity_id": "TEST",
                    "name": "测试事件",
                    "evidence": [
                        {
                            "seed": 30,
                            "event_actions": [{"option_id": 0}],
                            "fixture": {},
                            "after": saved,
                        }
                    ],
                }
            ]
        }
    }
    if changed:
        with pytest.raises(ValueError, match="实体结果不一致"):
            audit.replay_spot_checks(domain, per_category=1)
    else:
        assert audit.replay_spot_checks(domain, per_category=1)[0]["passed"]
    assert saved["deck"] == [["StrikeIronclad", False]]


def test_missing_execution_cannot_be_reported_as_success(monkeypatch):
    monkeypatch.setattr(audit.importlib, "import_module", lambda _: SimpleNamespace())
    with pytest.raises(ValueError, match="缺少"):
        audit.replay_spot_checks({"powers": {"entities": []}}, per_category=1)
