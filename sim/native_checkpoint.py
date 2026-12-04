"""从诊断存档投影当前地图已公开的第二首领；不返回其他存档字段。"""

from __future__ import annotations

from typing import Any


def with_public_second_boss(
    row: dict[str, Any], checkpoint: dict[str, Any] | None
) -> dict[str, Any]:
    """NMapScreen会创建第二首领点；NBossMapPoint读取其Encounter作显示。"""
    if checkpoint is None or row["map"].get("second_boss"):
        return row
    save = checkpoint["run_save"]
    act = row["map"]["act"]
    if save["current_act_index"] != act:
        return row
    second = save["acts"][act].get("rooms", {}).get("second_boss_id")
    bosses = [point for point in row["map"]["nodes"] if point[2] == "Boss"]
    if second is None or len(bosses) != 2:
        return row
    return {**row, "map": {**row["map"], "second_boss": second.rsplit(".", 1)[-1]}}
