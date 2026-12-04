"""取消概率过滤仍保留置信度诊断，不误用旧数据版本。"""

import pytest

from train.sft import unified_v2_protocol as protocol
from train.sft import unified_v2_unfiltered as entry
from train.sft.unified_curve_protocol import checkpoint_steps
from train.sft.unified_v2_report import confidence_table


def test_confidence_buckets_include_low_confidence():
    meta = [
        {"id": "low", "role": "DEFECT", "ascension": 0, "probability_bucket": "<0.5"},
        {"id": "high", "role": "DEFECT", "ascension": 0, "probability_bucket": ">0.95"},
    ]
    rows = [
        {"id": "low", "task": "teacher", "correct": False},
        {"id": "high", "task": "teacher", "correct": True},
    ]
    text = "\n".join(confidence_table({v: rows for v in ("initial", "v1", "v2")}, meta))
    assert "| 全部 | <0.5 | 1 | 0/1" in text
    assert "| 全部 | >0.95 | 1 | 1/1" in text
    assert "无该类样本（0个）" in text


def test_curve_steps_use_current_training_plan():
    assert checkpoint_steps(11998) == [*range(1000, 11001, 1000), 11998]
    assert checkpoint_steps(12000) == list(range(1000, 12001, 1000))
    assert checkpoint_steps(12017)[-2:] == [12000, 12017]
    with pytest.raises(ValueError):
        checkpoint_steps(0)


def test_original_data_directory_is_read_only(tmp_path, monkeypatch):
    old = tmp_path / "unified-v2"
    monkeypatch.setattr(protocol, "LOCAL", old)
    with pytest.raises(ValueError, match="旧版只读"):
        protocol.freeze_inputs()
    assert not old.exists()


def test_training_entry_keeps_original_environment(monkeypatch):
    seen = []
    monkeypatch.setattr(entry.os, "environ", dict(entry.os.environ))
    monkeypatch.setattr(entry.sys, "argv", ["entry", "--stage", "control"])
    monkeypatch.setattr(
        entry.subprocess, "run", lambda command, **kwargs: seen.append(command)
    )
    entry.main()
    assert seen[0][0] == "local/python"
    assert seen[0][-1] == "all"
    assert entry.os.environ["STS2_UNIFIED_GPUS"] == "0,1,2,3"
    assert entry.os.environ["STS2_UNIFIED_ROOT"].endswith("unified-v2-unfiltered")


def test_confidence_table_refuses_missing_ids():
    with pytest.raises(ValueError, match="ID不一致"):
        confidence_table({"initial": []}, [{"id": "missing"}])
