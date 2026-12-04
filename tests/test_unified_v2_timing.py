"""事后墙钟重建的时间与数量检查。"""

import pytest

from train.sft.unified_v2_timing import span, utc


def test_span_uses_wall_interval():
    row = span("任务", 100, 163, 10, "原始记录")
    assert row["seconds"] == 63 and row["n"] == 10
    assert utc(0) == "1970-01-01T00:00:00+00:00"


def test_negative_interval_rejected():
    with pytest.raises(ValueError):
        span("任务", 2, 1, 10, "原始记录")
