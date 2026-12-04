"""模板状态名称大小写兼容，未知名称不能伪装为0层。"""

import pytest

from datagen.knowledge.lean_checks import run_check


@pytest.mark.parametrize("name", ["Vulnerable", "VULNERABLE", "vulnerable"])
def test_power_name_is_canonicalized(name):
    result = run_check(
        {
            "id": "power-case",
            "template": "power_delta",
            "scenario": {"deck": ["BASH"]},
            "steps": [{"op": "play", "card": "BASH", "target": 0}],
            "checks": [
                {
                    "key": "applied",
                    "path": "enemy_power",
                    "power": name,
                    "measure": "delta",
                    "expected": 2,
                }
            ],
        }
    )
    assert result["status"] == "passed"
    assert result["observations"][0]["actual"] == 2


def test_unknown_power_does_not_silently_pass_as_zero():
    result = run_check(
        {
            "id": "misspelling",
            "template": "power_delta",
            "scenario": {"deck": ["BASH"]},
            "steps": [],
            "checks": [
                {
                    "path": "enemy_power",
                    "power": "Vulnerrable",
                    "measure": "value",
                    "expected": 0,
                }
            ],
        }
    )
    assert result["status"] == "review_only"
    assert "未知状态" in result["reason"]
