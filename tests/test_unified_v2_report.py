"""第二版报告的配对方向与五数统计回归。"""

import pytest

from train.sft.unified_v2_report import five, pairing, table


def test_five_quantiles():
    assert five([40, 10, 30, 0, 20]) == [0, 10, 20, 30, 40]
    assert five([4]) == [4, 4, 4, 4, 4]
    with pytest.raises(ValueError):
        five([])


def test_pairing_direction():
    result = pairing(
        {"a": True, "b": False, "c": True, "d": False},
        {"a": True, "b": True, "c": False, "d": False},
    )
    assert [result[k] for k in ("both_win", "v1_only", "v2_only", "both_lose")] == [
        1,
        1,
        1,
        1,
    ]
    assert result["net"] == 0 and result["p"] == 1
    improved = pairing({"a": False}, {"a": True})
    assert improved["v2_only"] == 1 and improved["net"] == 1


def test_pairing_rejects_different_keys():
    with pytest.raises(ValueError):
        pairing({"a": True}, {"b": True})


def test_table_escapes_cells():
    rows = table(["a", "b"], [["x|y", "z\nn"]])
    assert rows[2] == "| x／y | z n |"
